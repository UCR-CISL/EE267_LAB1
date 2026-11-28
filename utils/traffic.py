"""Seeded background traffic (cars and pedestrians), spawned by automatic_control.py itself.

The same --seed gives the same traffic on every run, in your runs and in graded runs. Everything is spawned and
ticked by one client: in CARLA 1.0 pedestrians only walk when the client that created them ticks the world.
"""
import random as pyrandom

import carla


class Traffic:
    def __init__(self, client, world, traffic_manager, n_vehicles=40, n_walkers=40, seed=1, avoid=None):
        self.client, self.world = client, world
        self.vehicles, self.walkers, self.controllers = [], [], []
        rng = pyrandom.Random(seed)
        tm = traffic_manager
        tm.set_random_device_seed(seed)
        tm.set_global_distance_to_leading_vehicle(2.5)
        world.set_pedestrians_seed(seed)

        bps = sorted(world.get_blueprint_library().filter("vehicle.*"), key=lambda b: b.id)
        bps = [b for b in bps if b.get_attribute("base_type").as_str() == "car"] or bps
        spots = list(world.get_map().get_spawn_points())
        if avoid is not None:                       # keep clear of the ego vehicle
            spots = [s for s in spots if s.location.distance(avoid) > 10.0]
        rng.shuffle(spots)
        batch = []
        for spot in spots[:n_vehicles]:
            bp = rng.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            batch.append(carla.command.SpawnActor(bp, spot).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
        if batch:
            self.vehicles = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]

        wbps = sorted(world.get_blueprint_library().filter("walker.pedestrian.*"), key=lambda b: b.id)
        for _ in range(5):                          # spawn spots can collide; retry (seeded, so still repeatable)
            batch = []
            for _ in range(n_walkers - len(self.walkers)):
                loc = world.get_random_location_from_navigation()
                if loc is None:
                    continue
                loc.z += 1.0
                bp = rng.choice(wbps)
                if bp.has_attribute("is_invincible"):
                    bp.set_attribute("is_invincible", "false")
                batch.append(carla.command.SpawnActor(bp, carla.Transform(loc)))
            if not batch:
                break
            self.walkers += [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
            if len(self.walkers) >= n_walkers:
                break
        if self.walkers:
            ctrl_bp = world.get_blueprint_library().find("controller.ai.walker")
            self.controllers = [r.actor_id for r in client.apply_batch_sync(
                [carla.command.SpawnActor(ctrl_bp, carla.Transform(), w) for w in self.walkers], True) if not r.error]
            world.tick()
            for c in world.get_actors(self.controllers):
                c.start()
                c.go_to_location(world.get_random_location_from_navigation())
                c.set_max_speed(1.4)
            world.tick()
        print("Traffic: %d vehicles, %d pedestrians (seed %d)" % (len(self.vehicles), len(self.walkers), seed))

    def destroy(self):
        for c in self.world.get_actors(self.controllers):
            c.stop()
        ids = self.controllers + self.walkers + self.vehicles
        self.client.apply_batch([carla.command.DestroyActor(i) for i in ids])
        self.vehicles, self.walkers, self.controllers = [], [], []
