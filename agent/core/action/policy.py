"""检查每次工具调用的参数、权限和预算。"""
import json

from agent.types.action.policy import ToolPolicy


def check_request(request, tool, validator, invocation, calls) -> ToolPolicy:
    args = request.arguments
    if request.arguments_raw:
        try:
            parsed = json.loads(request.arguments_raw)
        except (ValueError, TypeError):
            raise ValueError("invalid_argument_syntax") from None
        if not isinstance(parsed, dict) or parsed != args:
            raise ValueError("invalid_argument_syntax")
    error = next(validator.iter_errors(args), None)
    if error:
        raise ValueError(f"参数错误: {error.message}")
    contract = getattr(tool, "action_contract", None)
    if contract is None:
        # 隔离评测的模拟工具可以省略声明。
        policy = ToolPolicy(when_to_use="评测", when_not_to_use="真实操作")
    else:
        operation = args.get("operation") or args.get("action")
        policy = contract.operations.get(operation, contract.policy) if isinstance(operation, str) else contract.policy
    if policy.requires_approval or policy.risk in {"high", "critical"}:
        raise ValueError("approval_required")
    if policy.permission != "any" and not invocation.actor_id:
        raise ValueError("permission_denied")
    if policy.permission == "admin" and invocation.role != "admin":
        raise ValueError("permission_denied")
    if policy.permission == "owner" and invocation.role not in {"owner", "admin"}:
        raise ValueError("permission_denied")
    if calls >= policy.max_calls_per_turn:
        raise ValueError("max_calls_per_turn")
    return policy
