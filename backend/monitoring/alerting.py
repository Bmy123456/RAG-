"""
分级告警系统 — P0~P3 监控指标自动响应。

P0: Faithfulness < 0.6 持续 3 次 → 立即降级为"仅检索模式"或转人工
P1: Context Recall < 0.5 → 触发 Query 改写重试 / 扩大 Top-K
P2: Latency P99 > 5s → 检查向量库负载 / 切换小模型
P3: Token Cost 日预算 80% → 超时限流 / 切换便宜模型
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import IntEnum
from typing import Any


class AlertLevel(IntEnum):
    """告警级别。"""
    P0 = 0  # 紧急：降级/转人工
    P1 = 1  # 高：重试/扩大检索
    P2 = 2  # 中：性能优化
    P3 = 3  # 低：成本控制


@dataclass
class Alert:
    """告警记录。"""
    level: AlertLevel
    name: str
    message: str
    metric_value: float
    threshold: float
    action: str             # 触发的自动动作
    timestamp: str = ""
    resolved: bool = False

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


@dataclass
class AlertConfig:
    """告警配置。"""
    # P0: Faithfulness
    p0_faithfulness_threshold: float = 0.6
    p0_consecutive_count: int = 3
    p0_action: str = "degrade_to_retrieval_only"

    # P1: Context Recall
    p1_context_recall_threshold: float = 0.5
    p1_action: str = "retry_with_expanded_query"

    # P2: Latency
    p2_latency_p99_ms: float = 5000.0
    p2_action: str = "check_vectorstore_load"

    # P3: Token Cost
    p3_daily_budget: int = 500000
    p3_warn_ratio: float = 0.80
    p3_action: str = "rate_limit_or_switch_model"

    # 额外监控
    error_rate_threshold: float = 0.05       # 错误率 > 5%
    empty_retrieval_threshold: float = 0.15  # 空检索率 > 15%
    dislike_rate_threshold: float = 0.30     # 点踩率 > 30%


class AlertingEngine:
    """告警引擎。"""

    def __init__(self, config: AlertConfig | None = None):
        self._config = config or AlertConfig()
        self._alerts: list[Alert] = []
        self._faithfulness_history: deque = deque(maxlen=10)
        self._daily_tokens: int = 0
        self._daily_reset_date: str = ""
        self._degraded_mode: bool = False

    # -- 指标检查 -------------------------------------------------------------

    def check_faithfulness(self, score: float) -> Alert | None:
        """P0: 检查 Faithfulness。"""
        self._faithfulness_history.append(score)

        if score < self._config.p0_faithfulness_threshold:
            # 检查是否连续 N 次低于阈值
            recent = list(self._faithfulness_history)[-self._config.p0_consecutive_count:]
            if len(recent) >= self._config.p0_consecutive_count:
                if all(s < self._config.p0_faithfulness_threshold for s in recent):
                    alert = Alert(
                        level=AlertLevel.P0,
                        name="faithfulness_critical",
                        message=f"Faithfulness 连续 {self._config.p0_consecutive_count} 次低于 {self._config.p0_faithfulness_threshold}",
                        metric_value=score,
                        threshold=self._config.p0_faithfulness_threshold,
                        action=self._config.p0_action,
                    )
                    self._alerts.append(alert)
                    self._degraded_mode = True
                    return alert

        return None

    def check_context_recall(self, score: float) -> Alert | None:
        """P1: 检查 Context Recall。"""
        if score < self._config.p1_context_recall_threshold:
            alert = Alert(
                level=AlertLevel.P1,
                name="context_recall_low",
                message=f"Context Recall {score:.4f} < {self._config.p1_context_recall_threshold}",
                metric_value=score,
                threshold=self._config.p1_context_recall_threshold,
                action=self._config.p1_action,
            )
            self._alerts.append(alert)
            return alert
        return None

    def check_latency(self, p99_ms: float) -> Alert | None:
        """P2: 检查延迟。"""
        if p99_ms > self._config.p2_latency_p99_ms:
            alert = Alert(
                level=AlertLevel.P2,
                name="latency_high",
                message=f"Latency P99 {p99_ms:.0f}ms > {self._config.p2_latency_p99_ms:.0f}ms",
                metric_value=p99_ms,
                threshold=self._config.p2_latency_p99_ms,
                action=self._config.p2_action,
            )
            self._alerts.append(alert)
            return alert
        return None

    def check_token_budget(self, tokens_used: int) -> Alert | None:
        """P3: 检查 Token 预算。"""
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._daily_reset_date:
            self._daily_tokens = 0
            self._daily_reset_date = today

        self._daily_tokens += tokens_used

        if self._daily_tokens > self._config.p3_daily_budget * self._config.p3_warn_ratio:
            alert = Alert(
                level=AlertLevel.P3,
                name="token_budget_warn",
                message=f"日 Token 用量 {self._daily_tokens} 已达预算 {self._config.p3_daily_budget} 的 {self._daily_tokens*100//self._config.p3_daily_budget}%",
                metric_value=self._daily_tokens,
                threshold=self._config.p3_daily_budget * self._config.p3_warn_ratio,
                action=self._config.p3_action,
            )
            self._alerts.append(alert)
            return alert
        return None

    def check_error_rate(self, error_rate: float) -> Alert | None:
        """检查错误率。"""
        if error_rate > self._config.error_rate_threshold:
            alert = Alert(
                level=AlertLevel.P2,
                name="error_rate_high",
                message=f"错误率 {error_rate:.2%} > {self._config.error_rate_threshold:.2%}",
                metric_value=error_rate,
                threshold=self._config.error_rate_threshold,
                action="investigate_errors",
            )
            self._alerts.append(alert)
            return alert
        return None

    def check_empty_retrieval(self, empty_rate: float) -> Alert | None:
        """检查空检索率。"""
        if empty_rate > self._config.empty_retrieval_threshold:
            alert = Alert(
                level=AlertLevel.P1,
                name="empty_retrieval_high",
                message=f"空检索率 {empty_rate:.2%} > {self._config.empty_retrieval_threshold:.2%}",
                metric_value=empty_rate,
                threshold=self._config.empty_retrieval_threshold,
                action="expand_retrieval_scope",
            )
            self._alerts.append(alert)
            return alert
        return None

    # -- 综合检查 -------------------------------------------------------------

    def check_all(self, metrics: dict) -> list[Alert]:
        """综合检查所有指标。"""
        alerts = []

        if "faithfulness" in metrics:
            a = self.check_faithfulness(metrics["faithfulness"])
            if a:
                alerts.append(a)

        if "context_recall" in metrics:
            a = self.check_context_recall(metrics["context_recall"])
            if a:
                alerts.append(a)

        if "latency_p99_ms" in metrics:
            a = self.check_latency(metrics["latency_p99_ms"])
            if a:
                alerts.append(a)

        if "tokens_used" in metrics:
            a = self.check_token_budget(metrics["tokens_used"])
            if a:
                alerts.append(a)

        if "error_rate" in metrics:
            a = self.check_error_rate(metrics["error_rate"])
            if a:
                alerts.append(a)

        if "empty_retrieval_rate" in metrics:
            a = self.check_empty_retrieval(metrics["empty_retrieval_rate"])
            if a:
                alerts.append(a)

        return alerts

    # -- 状态查询 -------------------------------------------------------------

    @property
    def is_degraded(self) -> bool:
        """是否处于降级模式。"""
        return self._degraded_mode

    @property
    def daily_tokens(self) -> int:
        """今日已用 Token 数。"""
        return self._daily_tokens

    @property
    def remaining_budget(self) -> int:
        """剩余 Token 预算。"""
        return max(0, self._config.p3_daily_budget - self._daily_tokens)

    def get_recent_alerts(self, hours: int = 24, level: AlertLevel | None = None) -> list[Alert]:
        """获取最近告警。"""
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        alerts = [a for a in self._alerts if a.timestamp >= cutoff]
        if level is not None:
            alerts = [a for a in alerts if a.level == level]
        return alerts

    def get_alert_summary(self) -> dict:
        """获取告警摘要。"""
        recent_24h = self.get_recent_alerts(hours=24)
        by_level = {}
        for a in recent_24h:
            level_name = a.level.name
            by_level[level_name] = by_level.get(level_name, 0) + 1

        return {
            "total_24h": len(recent_24h),
            "by_level": by_level,
            "degraded_mode": self._degraded_mode,
            "daily_tokens": self._daily_tokens,
            "daily_budget": self._config.p3_daily_budget,
            "remaining_budget": self.remaining_budget,
        }

    def reset_degraded_mode(self):
        """手动退出降级模式。"""
        self._degraded_mode = False


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------

_alerting_engine: AlertingEngine | None = None


def get_alerting_engine() -> AlertingEngine:
    """获取全局告警引擎单例。"""
    global _alerting_engine
    if _alerting_engine is None:
        from backend.config.settings import ALERTING_CONFIG
        _alerting_engine = AlertingEngine(AlertConfig(**ALERTING_CONFIG.dict()))
    return _alerting_engine
