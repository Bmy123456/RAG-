"""生成 K8s 黄金测试集 (50 条)"""

import json
from pathlib import Path

test_set = []

# ═══════════════════════════════════════════
# 一、概念类 (15条)
# ═══════════════════════════════════════════

test_set.append({
    "id": "golden-001",
    "question": "Pod 到底是啥？跟容器啥关系？",
    "ground_truth_contexts": [
        "A Pod is the smallest deployable unit of computing that you can create and manage in Kubernetes.",
        "A Pod is a group of one or more containers, with shared storage and network resources, and a specification for how to run the containers."
    ],
    "golden_answer": "Pod 是 Kubernetes 中最小的可部署计算单元。一个 Pod 包含一个或多个容器，共享存储和网络资源。Pod 是容器的上层抽象，通常一个 Pod 运行一个主容器。",
    "source_file": "reference/glossary/pod.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-002",
    "question": "Service 是干嘛的，有几种类型？",
    "ground_truth_contexts": [
        "An abstract way to expose an application running on a set of Pods as a network service.",
        "Kubernetes gives Pods their own IP addresses and a single DNS name for a set of Pods, and can load-balance across them."
    ],
    "golden_answer": "Service 是将一组 Pod 暴露为网络服务的抽象方式。类型包括 ClusterIP（默认，仅集群内）、NodePort（节点端口）、LoadBalancer（云 LB）和 ExternalName（CNAME 映射）。",
    "source_file": "reference/glossary/service.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-003",
    "question": "Namespace 有啥用？是不是必须的？",
    "ground_truth_contexts": [
        "An abstraction used by Kubernetes to support isolation of multiple virtual clusters on the same physical cluster.",
        "Namespaces are intended for use in environments with many users spread across multiple teams, or projects."
    ],
    "golden_answer": "Namespace 用于在同一物理集群上支持多个虚拟集群隔离。适用于多用户/多团队环境。不是必须的，小规模可直接用 default 命名空间。",
    "source_file": "reference/glossary/namespace.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-004",
    "question": "Deployment 和 ReplicaSet 啥关系？",
    "ground_truth_contexts": [
        "A Deployment provides declarative updates for Pods and ReplicaSets.",
        "You describe a desired state in a Deployment, and the Deployment controller changes the actual state to the desired state at a controlled rate."
    ],
    "golden_answer": "Deployment 是 ReplicaSet 的上层抽象。Deployment 控制器自动创建和管理 ReplicaSet，ReplicaSet 再管理 Pod 副本。Deployment 提供声明式更新、回滚、扩缩容能力。",
    "source_file": "concepts/workloads/controllers/deployment.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-005",
    "question": "DaemonSet 跟 Deployment 有啥区别？",
    "ground_truth_contexts": [
        "A DaemonSet ensures that all (or some) Nodes run a copy of a Pod.",
        "As nodes are added to the cluster, Pods are added to them. As nodes are removed from the cluster, those Pods are garbage collected."
    ],
    "golden_answer": "DaemonSet 确保所有节点运行一个 Pod 副本，Deployment 确保指定数量的 Pod 副本运行。DaemonSet 适用于日志收集、监控代理等每节点运行场景。",
    "source_file": "concepts/workloads/controllers/daemonset.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-006",
    "question": "StatefulSet 什么场景用？",
    "ground_truth_contexts": [
        "StatefulSet is the workload API object used to manage stateful applications.",
        "Manages the deployment and scaling of a set of Pods, and provides guarantees about the ordering and uniqueness of these Pods."
    ],
    "golden_answer": "StatefulSet 用于有状态应用（数据库、消息队列等）。保证 Pod 有序部署/扩展/删除、稳定网络标识和持久存储。",
    "source_file": "concepts/workloads/controllers/statefulset.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-007",
    "question": "Ingress 是啥？跟 Service 啥关系？",
    "ground_truth_contexts": [
        "An API object that manages external access to the services in a cluster, typically HTTP.",
        "Ingress may provide load balancing, SSL termination and name-based virtual hosting."
    ],
    "golden_answer": "Ingress 管理集群外部 HTTP/HTTPS 访问，提供负载均衡、SSL 终止和虚拟主机。Service 是集群内部网络抽象，Ingress 在 Service 之上路由外部流量。",
    "source_file": "concepts/services-networking/ingress.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-008",
    "question": "ConfigMap 跟 Secret 有啥区别？",
    "ground_truth_contexts": [
        "A ConfigMap is an API object used to store non-confidential data in key-value pairs.",
        "Secrets are similar to ConfigMaps but are specifically intended to hold confidential data."
    ],
    "golden_answer": "ConfigMap 存储非机密配置数据，Secret 存储机密数据（密码、令牌等）。Secret 数据是 base64 编码（非加密），但有额外访问控制。两者都可以环境变量或卷挂载注入 Pod。",
    "source_file": "concepts/configuration/configmap.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-009",
    "question": "Pod 的生命周期有哪些阶段？",
    "ground_truth_contexts": [
        "Pending: The Pod has been accepted by the Kubernetes cluster, but one or more of the containers has not been made ready to run.",
        "Running: The Pod has been bound to a node, and all of the containers have been created.",
        "Succeeded: All containers in the Pod have terminated in success.",
        "Failed: All containers in the Pod have terminated, and at least one container has terminated in failure."
    ],
    "golden_answer": "5 个阶段：Pending（已接受但容器未就绪）、Running（已绑定节点，容器已创建）、Succeeded（所有容器成功终止）、Failed（至少一个容器失败）、Unknown（无法获取状态）。",
    "source_file": "concepts/workloads/pods/pod-lifecycle.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-010",
    "question": "节点（Node）是啥？有哪些状态？",
    "ground_truth_contexts": [
        "A node is a worker machine in Kubernetes.",
        "A Node's status contains: Addresses, Conditions, Capacity, Info.",
        "Conditions: Ready, MemoryPressure, DiskPressure, PIDPressure, NetworkUnavailable"
    ],
    "golden_answer": "Node 是工作机器（物理机或虚拟机）。状态包含：Addresses、Conditions（Ready/MemoryPressure/DiskPressure/PIDPressure/NetworkUnavailable）、Capacity、Info。",
    "source_file": "concepts/architecture/nodes.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-011",
    "question": "RBAC 是啥？怎么控制权限？",
    "ground_truth_contexts": [
        "Role-based access control (RBAC) is a method of regulating access based on the roles of individual users.",
        "Kubernetes uses four RBAC objects: Role, ClusterRole, RoleBinding, ClusterRoleBinding."
    ],
    "golden_answer": "RBAC 根据用户角色控制资源访问。四个对象：Role（命名空间级权限）、ClusterRole（集群级）、RoleBinding（绑定 Role 到用户）、ClusterRoleBinding（绑定 ClusterRole）。",
    "source_file": "concepts/security/rbac-good-practices.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-012",
    "question": "ResourceQuota 跟 LimitRange 有啥区别？",
    "ground_truth_contexts": [
        "A resource quota provides constraints that limit aggregate resource consumption per namespace.",
        "LimitRange provides constraints that can limit the resource allocations and consumption for each namespace."
    ],
    "golden_answer": "ResourceQuota 限制命名空间资源总消耗（总 CPU/内存/对象数）。LimitRange 限制单个 Pod/容器的资源范围。ResourceQuota 管总量，LimitRange 管单体。",
    "source_file": "concepts/policy/resource-quotas.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-013",
    "question": "啥是 PersistentVolume？跟 PVC 啥关系？",
    "ground_truth_contexts": [
        "A PersistentVolume (PV) is a piece of storage in the cluster that has been provisioned by an administrator.",
        "A PersistentVolumeClaim (PVC) is a request for storage by a user."
    ],
    "golden_answer": "PV 是集群中的存储资源（管理员预置或动态供应）。PVC 是用户的存储请求。PVC 消耗 PV，用户声明需要的大小和访问模式，系统自动绑定匹配的 PV。",
    "source_file": "concepts/storage/persistent-volumes.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-014",
    "question": "kube-scheduler 怎么决定 Pod 放哪？",
    "ground_truth_contexts": [
        "The Kubernetes scheduler watches for newly created Pods with no assigned node, and selects a node for them to run on.",
        "Scheduler factors in: resource requirements, constraints, affinity/anti-affinity, data locality, deadlines."
    ],
    "golden_answer": "kube-scheduler 监听未分配节点的 Pod，为其选择节点。考虑因素：资源需求、硬件/软件约束、亲和性/反亲和性、数据局部性、截止时间。",
    "source_file": "concepts/scheduling-eviction/kube-scheduler.md",
    "category": "concept",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-015",
    "question": "Kubernetes 对象有哪些常见字段？",
    "ground_truth_contexts": [
        "Kubernetes objects are persistent entities in the Kubernetes system.",
        "Every Kubernetes object includes two nested object fields: spec and status."
    ],
    "golden_answer": "每个对象都有 apiVersion、kind、metadata（名称/标签/注解）、spec（期望状态）和 status（实际状态，系统维护）。",
    "source_file": "concepts/overview/working-with-objects/kubernetes-objects.md",
    "category": "concept",
    "edge_case_type": None
})

# ═══════════════════════════════════════════
# 二、任务类 (15条)
# ═══════════════════════════════════════════

test_set.append({
    "id": "golden-016",
    "question": "怎么给 Pod 设置内存限制？",
    "ground_truth_contexts": [
        "To specify a memory request, include the resources:requests field.",
        "To specify a memory limit, include resources:limits.",
        "resources:\n  limits:\n    memory: \"200Mi\"\n  requests:\n    memory: \"100Mi\""
    ],
    "golden_answer": "在容器 spec 的 resources 字段设置。requests 设置最低保证，limits 设置上限。超过 limits 会被 OOMKill。",
    "source_file": "tasks/configure-pod-container/assign-memory-resource.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-017",
    "question": "怎么给容器配健康检查？",
    "ground_truth_contexts": [
        "Kubernetes provides liveness probes, readiness probes, and startup probes.",
        "Liveness probes: if fails, the kubelet kills the container.",
        "Readiness probes: if fails, removes Pod's IP from endpoints.",
        "Startup probes: disables other probes until it succeeds."
    ],
    "golden_answer": "三种探针：livenessProbe（失败重启容器）、readinessProbe（失败从端点移除）、startupProbe（成功前禁用其他探针）。支持 exec/httpGet/tcpSocket 检测方式。",
    "source_file": "tasks/configure-pod-container/configure-liveness-readiness-startup-probes.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-018",
    "question": "Deployment 怎么回滚？",
    "ground_truth_contexts": [
        "You can roll back a Deployment by using kubectl rollout undo.",
        "To roll back to a specific revision: kubectl rollout undo deployment/<name> --to-revision=N."
    ],
    "golden_answer": "kubectl rollout undo deployment/<name> 回滚上一版本。指定版本加 --to-revision=N。查看历史：kubectl rollout history deployment/<name>。",
    "source_file": "concepts/workloads/controllers/deployment.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-019",
    "question": "怎么创建 namespace？",
    "ground_truth_contexts": [
        "kubectl create namespace <name>",
        "You can also create a Namespace using a YAML file."
    ],
    "golden_answer": "kubectl create namespace my-ns 或用 YAML 定义 kind: Namespace 后 kubectl apply。",
    "source_file": "reference/glossary/namespace.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-020",
    "question": "怎么用 kubeadm 初始化集群？",
    "ground_truth_contexts": [
        "kubeadm init bootstraps a Kubernetes control-plane node.",
        "The init process: preflight checks, generating certificates, generating kubeconfig, bootstrapping control plane, installing addons."
    ],
    "golden_answer": "kubeadm init。过程：预检查 → 证书生成 → kubeconfig → 控制平面引导 → 插件安装。完成后输出 join 命令。可通过 --pod-network-cidr 指定网络段。",
    "source_file": "reference/setup-tools/kubeadm/kubeadm-init.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-021",
    "question": "怎么实现零停机部署？",
    "ground_truth_contexts": [
        "Rolling update strategy replaces old Pods with new ones incrementally.",
        "maxSurge and maxUnavailable control the rollout speed.",
        "readinessProbe ensures new Pods are ready before receiving traffic."
    ],
    "golden_answer": "Deployment RollingUpdate 策略 + readinessProbe。配置 maxSurge 和 maxUnavailable 控制速度，新 Pod 就绪后才接流量。",
    "source_file": "concepts/workloads/controllers/deployment.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-022",
    "question": "Pod 一直 CrashLoopBackOff 怎么排查？",
    "ground_truth_contexts": [
        "CrashLoopBackOff means the Pod is crashing repeatedly.",
        "kubectl describe pod shows events.",
        "kubectl logs shows container stdout/stderr."
    ],
    "golden_answer": "kubectl describe pod 看 Events → kubectl logs 看日志 → kubectl logs --previous 看上次崩溃日志 → 检查 livenessProbe 和资源 limits。",
    "source_file": "concepts/workloads/pods/pod-lifecycle.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-023",
    "question": "怎么让 Pod 只调度到特定节点？",
    "ground_truth_contexts": [
        "nodeSelector specifies key-value pairs. Node must have matching labels.",
        "nodeAffinity provides more flexible rules with required and preferred."
    ],
    "golden_answer": "kubectl label nodes <node> disktype=ssd 打标签，Pod 中设置 nodeSelector.disktype: ssd。或用 nodeAffinity 支持 required/preferred 规则。",
    "source_file": "concepts/scheduling-eviction/kube-scheduler.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-024",
    "question": "怎么暴露 Deployment 给外部访问？",
    "ground_truth_contexts": [
        "kubectl expose deployment <name> --type=LoadBalancer --port=80",
        "Service types: ClusterIP, NodePort, LoadBalancer, ExternalName."
    ],
    "golden_answer": "kubectl expose deployment my-app --type=LoadBalancer --port=80。或用 Ingress 暴露 HTTP/HTTPS。",
    "source_file": "tasks/run-application/run-stateless-application-deployment.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-025",
    "question": "怎么给 Pod 配 CPU？",
    "ground_truth_contexts": [
        "To specify a CPU request, include resources:requests.cpu.",
        "To specify a CPU limit, include resources:limits.cpu.",
        "CPU is in cores. 100m means 0.1 core."
    ],
    "golden_answer": "resources.requests.cpu 设置请求，resources.limits.cpu 设置上限。单位：0.5=半核，100m=0.1核。超限被节流（不被杀）。",
    "source_file": "tasks/configure-pod-container/assign-cpu-resource.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-026",
    "question": "怎么查看所有 Pod？",
    "ground_truth_contexts": [
        "kubectl get pods lists all Pods in current namespace.",
        "kubectl get pods --all-namespaces lists across all namespaces.",
        "kubectl get pods -o wide shows Node and IP."
    ],
    "golden_answer": "kubectl get pods（当前 ns）、-A（所有 ns）、-o wide（显示节点/IP）、-l app=nginx（标签过滤）。",
    "source_file": "concepts/workloads/pods/pod-lifecycle.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-027",
    "question": "怎么扩容 Deployment？",
    "ground_truth_contexts": [
        "kubectl scale deployment <name> --replicas=<number>",
        "You can also set up autoscaling with kubectl autoscale."
    ],
    "golden_answer": "kubectl scale deployment my-app --replicas=5。自动扩缩容：kubectl autoscale deployment my-app --min=2 --max=10 --cpu-percent=80。",
    "source_file": "concepts/workloads/controllers/deployment.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-028",
    "question": "怎么创建 ConfigMap？",
    "ground_truth_contexts": [
        "kubectl create configmap my-config --from-literal=key1=value1",
        "kubectl create configmap my-config --from-file=path/to/bar"
    ],
    "golden_answer": "三种方式：字面值（--from-literal）、文件（--from-file）、YAML（kubectl apply）。Pod 中通过 env 或 volumeMount 引用。",
    "source_file": "concepts/configuration/configmap.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-029",
    "question": "怎么查看发布状态？",
    "ground_truth_contexts": [
        "kubectl rollout status deployment/<name> shows the rollout status.",
        "kubectl rollout history deployment/<name> shows revision history."
    ],
    "golden_answer": "kubectl rollout status deployment/my-app（实时状态）、kubectl rollout history（修订历史）、kubectl describe deployment（详细信息）。",
    "source_file": "concepts/workloads/controllers/deployment.md",
    "category": "task",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-030",
    "question": "怎么设置启动探针？",
    "ground_truth_contexts": [
        "Startup probes are useful for containers that take a long time to start.",
        "If a startup probe is configured, it disables readiness and liveness probes until it succeeds."
    ],
    "golden_answer": "容器 spec 添加 startupProbe。成功前 liveness/readiness 探针被禁用。适用于启动慢的应用（如 Java）。",
    "source_file": "tasks/configure-pod-container/configure-liveness-readiness-startup-probes.md",
    "category": "task",
    "edge_case_type": None
})

# ═══════════════════════════════════════════
# 三、参考类 (5条)
# ═══════════════════════════════════════════

test_set.append({
    "id": "golden-031",
    "question": "kubectl apply 跟 create 有啥区别？",
    "ground_truth_contexts": [
        "kubectl create creates a new resource. Fails if already exists.",
        "kubectl apply creates or updates. Supports idempotent operations."
    ],
    "golden_answer": "create 是命令式创建（已存在报错），apply 是声明式管理（不存在则创建，已存在则更新）。推荐 apply，支持幂等操作。",
    "source_file": "reference/setup-tools/kubeadm/kubeadm-init.md",
    "category": "reference",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-032",
    "question": "restartPolicy 有哪几种？",
    "ground_truth_contexts": [
        "restartPolicy: Always (default), OnFailure, Never.",
        "Always: restart regardless of exit code.",
        "OnFailure: restart only if non-zero exit code.",
        "Never: never restart."
    ],
    "golden_answer": "Always（默认，总重启）、OnFailure（非零退出码重启）、Never（永不重启）。Deployment/StatefulSet/DaemonSet 必须用 Always。",
    "source_file": "concepts/workloads/pods/pod-lifecycle.md",
    "category": "reference",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-033",
    "question": "Service 的 sessionAffinity 有啥用？",
    "ground_truth_contexts": [
        "Session affinity ensures traffic from a client is directed to the same Pod.",
        "Kubernetes offers: None (default) and ClientIP."
    ],
    "golden_answer": "确保同一客户端流量始终路由到同一 Pod。类型：None（默认）和 ClientIP（基于客户端 IP，可设超时）。",
    "source_file": "concepts/services-networking/service.md",
    "category": "reference",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-034",
    "question": "emptyDir 跟 hostPath 有啥区别？",
    "ground_truth_contexts": [
        "emptyDir: initially empty, all containers in Pod can read/write. Data deleted when Pod is removed.",
        "hostPath: mounts a file or directory from the host node's filesystem."
    ],
    "golden_answer": "emptyDir 是 Pod 级临时存储（Pod 删除数据丢失），hostPath 挂载宿主机文件（数据持久但有安全风险）。emptyDir 适合缓存，hostPath 适合访问节点系统文件。",
    "source_file": "concepts/storage/persistent-volumes.md",
    "category": "reference",
    "edge_case_type": None
})

test_set.append({
    "id": "golden-035",
    "question": "什么是 Pod 优先级和抢占？",
    "ground_truth_contexts": [
        "Pod Priority indicates importance relative to other Pods.",
        "If a Pod cannot be scheduled, the scheduler preempts lower-priority Pods."
    ],
    "golden_answer": "Pod Priority 表示重要性。无法调度时调度器抢占低优先级 Pod。通过 PriorityClass 定义，Pod 通过 priorityClassName 引用。",
    "source_file": "concepts/scheduling-eviction/kube-scheduler.md",
    "category": "reference",
    "edge_case_type": None
})

# ═══════════════════════════════════════════
# 四、边界 Case (15条，30%)
# ═══════════════════════════════════════════

# 过时配置 (5条)
test_set.append({
    "id": "golden-036",
    "question": "怎么用 PodSecurityPolicy 限制容器权限？",
    "ground_truth_contexts": [
        "PodSecurityPolicy was deprecated in v1.21, removed in v1.25.",
        "Use Pod Security Admission instead."
    ],
    "golden_answer": "PodSecurityPolicy 已在 v1.25 移除。应使用 Pod Security Admission（PSA），通过 Pod Security Standards（Privileged/Baseline/Restricted）三级控制。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "outdated_config"
})

test_set.append({
    "id": "golden-037",
    "question": "extensions/v1beta1 的 Deployment 怎么写？",
    "ground_truth_contexts": [
        "Deployment was promoted to apps/v1 in v1.9.",
        "extensions/v1beta1 removed in v1.16."
    ],
    "golden_answer": "extensions/v1beta1 已在 v1.16 移除。应使用 apiVersion: apps/v1。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "outdated_config"
})

test_set.append({
    "id": "golden-038",
    "question": "怎么用 --docker 参数配置 kubelet？",
    "ground_truth_contexts": [
        "Dockershim was deprecated in v1.20, removed in v1.24.",
        "Kubernetes now uses containerd or CRI-O."
    ],
    "golden_answer": "Dockershim 已在 v1.24 移除，kubelet 不再支持 --docker。应迁移到 containerd 或 CRI-O。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "outdated_config"
})

test_set.append({
    "id": "golden-039",
    "question": "Ingress 的 extensions/v1beta1 怎么用？",
    "ground_truth_contexts": [
        "Ingress promoted to networking.k8s.io/v1 in v1.19.",
        "extensions/v1beta1 removed in v1.22."
    ],
    "golden_answer": "已移除。使用 networking.k8s.io/v1。pathType 变为必填，backend 改为 service.name/service.port。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "outdated_config"
})

test_set.append({
    "id": "golden-040",
    "question": "怎么用 kubectl run 创建 Deployment？",
    "ground_truth_contexts": [
        "Starting from v1.18, kubectl run only creates Pods, not Deployments.",
        "Use kubectl create deployment instead."
    ],
    "golden_answer": "kubectl run 在 v1.18 后只创建 Pod。创建 Deployment 用 kubectl create deployment my-app --image=nginx。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "outdated_config"
})

# 模糊提问 (5条)
test_set.append({
    "id": "golden-041",
    "question": "集群挂了怎么办？",
    "ground_truth_contexts": [
        "Cluster issues: control plane failure, node failure, network issues, etcd corruption, certificate expiration."
    ],
    "golden_answer": "问题太模糊。请提供：1) 控制平面还是节点？2) 错误信息？3) 最近操作？基础排查：kubectl get nodes、kubectl get pods -A、journalctl -u kubelet。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "ambiguous_query"
})

test_set.append({
    "id": "golden-042",
    "question": "网络不通咋整？",
    "ground_truth_contexts": [
        "Network issues can occur at: Pod-to-Pod, Pod-to-Service, external-to-Service, DNS."
    ],
    "golden_answer": "需要明确：1) 哪里不通？2) CNI 插件？3) 错误信息？排查：kubectl get pods -n kube-system、ping 测试、nslookup kubernetes.default。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "ambiguous_query"
})

test_set.append({
    "id": "golden-043",
    "question": "Pod 起不来",
    "ground_truth_contexts": [
        "Pods can fail to start: image pull errors, insufficient resources, configuration errors, volume failures."
    ],
    "golden_answer": "请提供 Pod 状态。排查：kubectl describe pod 看 Events、kubectl logs 看日志。常见原因：镜像拉取失败、资源不足、配置错误。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "ambiguous_query"
})

test_set.append({
    "id": "golden-044",
    "question": "这个怎么部署？",
    "ground_truth_contexts": [],
    "golden_answer": "根据现有资料无法回答。请提供：1) 什么应用？2) 部署方式？3) 特殊需求？",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "ambiguous_query"
})

test_set.append({
    "id": "golden-045",
    "question": "性能不好",
    "ground_truth_contexts": [],
    "golden_answer": "根据现有资料无法回答。请明确：1) 什么性能？2) 有指标吗？3) 最近变更？",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "ambiguous_query"
})

# 多跳问题 (5条)
test_set.append({
    "id": "golden-046",
    "question": "怎么实现蓝绿部署+自动回滚+资源限制？",
    "ground_truth_contexts": [
        "Blue-green: two identical environments, switch traffic.",
        "Deployment rollback: kubectl rollout undo.",
        "ResourceQuota limits aggregate resource consumption.",
        "resources.limits controls per-container usage."
    ],
    "golden_answer": "组合：1) 两个 Deployment（blue/green）+ Service selector 切换；2) Deployment revision 保留 + kubectl rollout undo；3) ResourceQuota 限命名空间总量 + resources.limits 限单容器。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "multi_hop"
})

test_set.append({
    "id": "golden-047",
    "question": "多租户怎么隔离资源和网络？",
    "ground_truth_contexts": [
        "Namespaces provide isolation.",
        "ResourceQuota limits resource consumption.",
        "NetworkPolicy controls traffic flow.",
        "RBAC controls access."
    ],
    "golden_answer": "组合：Namespace 隔离 → ResourceQuota 限总量 → NetworkPolicy 控网络 → RBAC 控权限 → LimitRange 防单体耗尽。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "multi_hop"
})

test_set.append({
    "id": "golden-048",
    "question": "怎么让应用优雅关闭不丢请求？",
    "ground_truth_contexts": [
        "SIGTERM sent when Pod is deleted.",
        "terminationGracePeriodSeconds for graceful shutdown.",
        "preStop hooks run before termination.",
        "readinessProbe controls traffic routing."
    ],
    "golden_answer": "组合：preStop hook 清理 → 应用处理 SIGTERM 拒绝新请求 → readinessProbe 失败移出端点 → terminationGracePeriodSeconds 设足够超时。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "multi_hop"
})

test_set.append({
    "id": "golden-049",
    "question": "怎么实现高可用有状态应用（如 Redis 集群）？",
    "ground_truth_contexts": [
        "StatefulSet provides ordering and uniqueness guarantees.",
        "PersistentVolumeClaim provides durable storage.",
        "Headless Service provides stable network identity.",
        "PodDisruptionBudget limits disruption."
    ],
    "golden_answer": "组合：StatefulSet 有序部署 + Headless Service 稳定 DNS + volumeClaimTemplates 独立存储 + PDB 最少可用副本 + readinessProbe 健康检查。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "multi_hop"
})

test_set.append({
    "id": "golden-050",
    "question": "怎么在不影响线上服务的情况下升级集群？",
    "ground_truth_contexts": [
        "kubeadm upgrade apply upgrades the control plane.",
        "kubectl drain safely evicts Pods from a node.",
        "kubectl uncordon marks node as schedulable.",
        "PodDisruptionBudget limits disruption."
    ],
    "golden_answer": "步骤：备份 etcd → kubeadm upgrade plan → kubeadm upgrade apply（控制平面）→ 工作节点：kubectl drain → 升级 kubelet → kubectl uncordon。配合 PDB 确保可用副本。",
    "source_file": "edge_case",
    "category": "edge_case",
    "edge_case_type": "multi_hop"
})

# 保存
output = Path('data/evaluation/golden_test_set.jsonl')
with open(output, 'w', encoding='utf-8') as f:
    for case in test_set:
        f.write(json.dumps(case, ensure_ascii=False) + '\n')

# 统计
total = len(test_set)
edge = sum(1 for c in test_set if c.get('edge_case_type'))
cats = {}
for c in test_set:
    cat = c.get('category', '?')
    cats[cat] = cats.get(cat, 0) + 1

print(f'Total: {total} | Edge: {edge} ({edge*100//total}%)')
print(f'Categories: {cats}')
print(f'Saved: {output}')
