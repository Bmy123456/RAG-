from __future__ import annotations

from datetime import datetime

from backend.tasks.celery_app import celery_app
from backend.tasks.context import task_context


@celery_app.task(bind=True, name="backend.tasks.evaluation.run_offline_evaluation", autoretry_for=(Exception,), retry_backoff=True, max_retries=2)
def run_offline_evaluation(self, evaluation_run_id: int, headers: dict | None = None):
    with task_context(headers):
        import json
        import time
        from backend.core.access_control import build_security_context
        from backend.db.session import SessionLocal
        from backend.evaluation.evaluate_retrieval import evaluate_retrieval
        from backend.models.observability import EvaluationDataset, EvaluationDatasetItem, EvaluationRun, EvaluationVariant
        from backend.models.user import User
        with SessionLocal() as db:
            run = db.query(EvaluationRun).filter(EvaluationRun.id == evaluation_run_id).first()
            if run is None:
                raise ValueError("evaluation run does not exist")
            run.status = "running"
            run.started_at = datetime.utcnow()
            db.commit()
            dataset = db.query(EvaluationDataset).filter(
                EvaluationDataset.id == run.dataset_id,
                EvaluationDataset.tenant_id == run.tenant_id,
            ).first()
            user = db.query(User).filter(User.id == run.started_by, User.tenant_id == run.tenant_id).first()
            if dataset is None or user is None:
                raise ValueError("evaluation dataset or tenant user does not exist")
            security = build_security_context(db, user, dataset.kb_id)
            items = db.query(EvaluationDatasetItem).filter(EvaluationDatasetItem.dataset_id == dataset.id).all()
            configuration = json.loads(run.configuration_json or "{}")
            variants = configuration.get("variants") or [
                {"name": "Dense", "strategy": "dense"},
                {"name": "BM25", "strategy": "sparse"},
                {"name": "Hybrid", "strategy": "hybrid"},
            ]
            summaries = {}
            for variant in variants:
                strategy = variant.get("strategy", "hybrid")
                test_data = [{
                    "query": item.question,
                    "relevant_doc_ids": json.loads(item.relevant_chunk_ids_json or "[]"),
                    "kb_id": dataset.kb_id,
                    "strategy": strategy,
                } for item in items]
                started = time.perf_counter()
                metrics = evaluate_retrieval(test_data, db, security_context=security)
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                existing = db.query(EvaluationVariant).filter(
                    EvaluationVariant.evaluation_run_id == run.id,
                    EvaluationVariant.name == variant.get("name", strategy),
                ).first()
                row = existing or EvaluationVariant(
                    evaluation_run_id=run.id, name=variant.get("name", strategy), strategy=strategy,
                )
                row.configuration_json = json.dumps(variant, ensure_ascii=False)
                row.metrics_json = json.dumps(metrics, ensure_ascii=False)
                row.latency_ms = elapsed_ms
                if existing is None:
                    db.add(row)
                summaries[row.name] = metrics
            run.status = "completed"
            run.summary_json = json.dumps(summaries, ensure_ascii=False)
            run.completed_at = datetime.utcnow()
            db.commit()
        return {"evaluation_run_id": evaluation_run_id, "status": "completed", "variants": len(variants)}
