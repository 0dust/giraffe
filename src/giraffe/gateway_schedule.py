"""Gateway deferral facts shared by preview and execution."""

from typing import NamedTuple

from .gateway_access import deferred_for_shared_targets as defer_gateway_access
from .gateway_attribution import deferred_for_shared_targets as defer_gateway_attribution
from .gateway_policy import deferred_for_shared_targets as defer_gateway_policy


class GatewaySchedule(NamedTuple):
    defer_access: bool
    defer_policy: bool
    defer_attribution: bool
    cross_target_attribution: bool


def gateway_schedule(config):
    defer_access = defer_gateway_access(config)
    cross_target_attribution = defer_gateway_attribution(config)
    defer_attribution = cross_target_attribution or (defer_access and "gateway_attribution" in config.checks)
    policy = config.gateway_policy
    defer_policy = defer_gateway_policy(config) or (
        defer_access and "gateway_policy" in config.checks and policy is not None and policy.supported
    )
    return GatewaySchedule(defer_access, defer_policy, defer_attribution, cross_target_attribution)
