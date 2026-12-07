"""Rendering package: cloth geometry, procedural props, patterns, and shaders."""
from rendering.cloth_shader import TexturedClothMesh, TexturedClothProgram
from rendering.mesh import ClothMeshGeometry
from rendering.props import (
    make_clothes_rack_meshes,
    make_hanger_mesh,
    make_hanger_meshes,
    make_mannequin_meshes,
)
from rendering.renderer import SceneRenderer, WardrobeRenderer
from rendering.textures import create_pattern_textures

__all__ = [
    "ClothMeshGeometry",
    "SceneRenderer",
    "TexturedClothMesh",
    "TexturedClothProgram",
    "WardrobeRenderer",
    "create_pattern_textures",
    "make_clothes_rack_meshes",
    "make_hanger_mesh",
    "make_hanger_meshes",
    "make_mannequin_meshes",
]
