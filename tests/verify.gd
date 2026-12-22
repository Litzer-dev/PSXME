extends SceneTree

func _initialize():
    call_deferred("verify")

func verify():
    var character = load("res://PSXME/character.tscn").instantiate()
    root.add_child(character)
    await process_frame
    var skeletons = character.find_children("*", "Skeleton3D", true, false)
    var meshes = character.find_children("*", "MeshInstance3D", true, false)
    var valid = skeletons.size() > 0 and skeletons[0].get_bone_count() > 0 and meshes.size() == 2
    valid = valid and character.find_children("*", "AnimationPlayer", true, false).is_empty()
    for mesh in meshes:
        var mat = mesh.get_active_material(0)
        valid = valid and mat is ShaderMaterial and mat.get_shader_parameter("atlas") != null
    print("PASS" if valid else "FAIL")
    quit(0 if valid else 1)
