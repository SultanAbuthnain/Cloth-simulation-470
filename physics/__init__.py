"""Physics package: cloth grids, 3D T-shirt garments, Jacobi constraints, and collisions."""
from physics.cloth import ClothSimulation
from physics.collisions import (
    BodyCollider,
    CollisionSystem,
    MannequinProfile,
    make_mannequin_collider,
    make_rack_collider,
)
from physics.constraints import ConstraintSystem
from physics.garment import TShirtCloth
from physics.self_collision import SelfCollisionSystem, resolve_inter_cloth_collisions

__all__ = [
    "BodyCollider",
    "ClothSimulation",
    "CollisionSystem",
    "ConstraintSystem",
    "MannequinProfile",
    "SelfCollisionSystem",
    "TShirtCloth",
    "make_mannequin_collider",
    "make_rack_collider",
    "resolve_inter_cloth_collisions",
]
