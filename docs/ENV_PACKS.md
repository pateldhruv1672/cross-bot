# Environment packs

An env pack is everything environment-specific, as data: `envs/<pack>/pack.yaml` (or `configs/envpacks/<pack>.yaml`),
schema `crossbot.env_pack/v1`, loaded by `crossbot.core.envpack.load_envpack(name)`.

| Field | Meaning |
|---|---|
| `scene` | USD stage + builder (Isaac) |
| `maps` | `semantic` (layout priors JSON) and `occupancy` (Nav2 map yaml/pgm) |
| `priors` | `crossbot.priors/v1` file, or a `semantic_collections` adapter over an existing semantic JSON (collections, singletons, regions, planar, extra_entities) |
| `scenario` | hidden facts that only observation can reveal (faults), with `variants` |
| `observation` | per-predicate sensing ranges; `enclosed` range for parts inside units |
| `rules` | forward rules (`brew`, `module_replaced`, `delivered`) |
| `concepts` | vocabulary for perception and prompts |
| `registry` | default policy registry for this pack |
| `deployment` | where each robot starts: `spawn` (mobile) or `mount` (fixed); `default_spawn` for onboarded robots |
| `tasks` | templates: params with defaults, `bindings: {var: {query, after}}`, `steps` (skill, params, after, `prefer` role hints), `success`, `examples` |

Packs today: `coffee_lab` (wraps the coffee_env workstream's layout by reference; task `serve_coffee` = the user's
serving workflow of 2026-11-11 23:52) and `datacenter` (new; see `envs/datacenter/README.md`).

Rules for a new pack: no code changes; quote `"on"` in YAML (YAML 1.1 reads bare `on` as true); keep layout priors
(`source=layout`) separate from observations; scenario facts must not appear in priors.
