"""Decentralized runtime: each robot runs its own agent loop (crossbot.runtime.robot); robots coordinate only through the
shared memory canvas and the durable handover log. crossbot.runtime.harness launches and observes robot processes for
tests and demos; it never plans, allocates or sequences their work."""
