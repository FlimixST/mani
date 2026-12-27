use glam::{Affine3A, Mat4, Vec3};
use mani_mmd::mmd_anim_format::vpd::VpdBonePose;
use mani_mmd::mmd_anim_format::{
    PmxPartsBoneDescriptor, PmxPartsDescriptor, PmxPartsIndexSizes, PmxPartsInput,
    PmxPartsMorphDescriptor, PmxPartsRigidBodyDescriptor, PmxPartsVertexMorphOffset,
    VmdPartsDescriptor, VmdPartsInput, VmdPartsNameEntry, VpdParsedPose,
    build_pmx_model_from_parts, build_vmd_animation_from_parts, export_pmx_model,
    export_vmd_animation, export_vpd_pose,
};
use mani_mmd::mmd_anim_runtime::PhysicsMode;
use mani_mmd::myth_resources::material::Material;
use mani_mmd::myth_scene::skeleton::Skeleton;
use mani_mmd::{
    MMD_TO_METERS, MmdError, MmdModel, MmdMythRig, MmdSphereMode, MmdToonMaterial, load_vpd_bytes,
    pmx_skinning_matrix_to_myth,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn build_test_pmx_bytes() -> Result<Vec<u8>, String> {
    let descriptor = PmxPartsDescriptor {
        version: 2.0,
        encoding: "utf-8".to_owned(),
        name: "test_model".to_owned(),
        english_name: "test_model".to_owned(),
        comment: String::new(),
        english_comment: String::new(),
        material_name: "body".to_owned(),
        english_material_name: "body".to_owned(),
        materials: Vec::new(),
        bones: vec![
            PmxPartsBoneDescriptor {
                name: "root".to_owned(),
                english_name: "root".to_owned(),
                parent_index: -1,
                layer: 0,
                position: [0.0, 0.0, 0.0],
                tail_index: -1,
                tail_position: None,
                rotatable: true,
                translatable: true,
                visible: true,
                enabled: true,
            },
            PmxPartsBoneDescriptor {
                name: "hair".to_owned(),
                english_name: "hair".to_owned(),
                parent_index: 0,
                layer: 0,
                position: [0.0, 10.0, 0.0],
                tail_index: -1,
                tail_position: None,
                rotatable: true,
                translatable: true,
                visible: true,
                enabled: true,
            },
        ],
        morphs: vec![PmxPartsMorphDescriptor {
            name: "smile".to_owned(),
            english_name: "smile".to_owned(),
            panel: "mouth".to_owned(),
            kind: "vertex".to_owned(),
            vertex_offsets: vec![PmxPartsVertexMorphOffset {
                vertex_index: 0,
                position: [0.0, 2.0, 0.0],
            }],
            group_offsets: Vec::new(),
        }],
        display_frames: Vec::new(),
        rigid_bodies: vec![PmxPartsRigidBodyDescriptor {
            name: "hair_body".to_owned(),
            english_name: "hair_body".to_owned(),
            bone_index: 1,
            group: 0,
            mask: 0xffff,
            shape: "sphere".to_owned(),
            size: [0.5, 0.0, 0.0],
            position: [0.0, 10.0, 0.0],
            rotation: [0.0, 0.0, 0.0],
            mass: 1.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            restitution: 0.0,
            friction: 0.5,
            mode: "dynamic".to_owned(),
        }],
        joints: Vec::new(),
        index_sizes: PmxPartsIndexSizes::default(),
    };

    let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let normals = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let uvs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let indices = [0, 1, 2];
    let skin_indices = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let skin_weights = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let edge_scale = [1.0, 1.0, 1.0];

    let parsed = build_pmx_model_from_parts(PmxPartsInput {
        descriptor,
        positions_xyz: &positions,
        normals_xyz: &normals,
        uvs_xy: &uvs,
        indices: &indices,
        skin_indices: &skin_indices,
        skin_weights: &skin_weights,
        edge_scale: &edge_scale,
    })?;
    Ok(export_pmx_model(&parsed))
}

fn build_test_vmd_bytes() -> Result<Vec<u8>, String> {
    let descriptor = VmdPartsDescriptor {
        schema: "mmd-anim-vmd-parts".to_owned(),
        version: 1,
        model_name: "test_model".to_owned(),
        model_name_bytes: b"test_model".to_vec(),
        bone_names: vec![VmdPartsNameEntry {
            name: "root".to_owned(),
            name_bytes: b"root".to_vec(),
        }],
        morph_names: vec![VmdPartsNameEntry {
            name: "smile".to_owned(),
            name_bytes: b"smile".to_vec(),
        }],
        camera_frames: Vec::new(),
        light_frames: Vec::new(),
        self_shadow_frames: Vec::new(),
        property_frames: Vec::new(),
    };

    let linear_interp = [20u8; 64];
    let mut interpolations = [0u8; 128];
    interpolations[..64].copy_from_slice(&linear_interp);
    interpolations[64..].copy_from_slice(&linear_interp);

    let parsed = build_vmd_animation_from_parts(VmdPartsInput {
        descriptor,
        bone_name_indices: &[0, 0],
        bone_frames: &[0, 30],
        bone_translations_xyz: &[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        bone_rotations_xyzw: &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        bone_interpolations: &interpolations,
        morph_name_indices: &[0, 0],
        morph_frames: &[0, 30],
        morph_weights: &[0.0, 1.0],
    })?;
    Ok(export_vmd_animation(&parsed))
}

#[test]
fn pmx_model_parses_metadata_and_steps_bullet_physics() -> TestResult {
    let pmx_bytes = build_test_pmx_bytes()?;
    let model = MmdModel::from_pmx_bytes(&pmx_bytes)?;

    assert_eq!(model.bone_count(), 2);
    assert_eq!(model.morph_count(), 1);
    assert!(model.find_bone("root").is_some());
    let hair_bone = model.find_bone("hair").ok_or("missing hair bone")?;
    assert!(model.find_morph("smile").is_some());
    assert_eq!(model.materials().len(), 1);
    assert_eq!(model.materials()[0].sphere_mode, MmdSphereMode::None);

    let mut player = model.instantiate_with_physics()?;
    assert!(player.has_physics());
    assert_eq!(player.physics_mode(), PhysicsMode::Live);

    let clip = model.load_vmd_bytes(&build_test_vmd_bytes()?)?;
    let y_after_reset = player
        .world_matrix(hair_bone)
        .ok_or("missing hair world matrix")?
        .w_axis
        .y;

    player.evaluate_frame(&clip, 15.0, 1.0 / 30.0)?;
    let y_after_step = player
        .world_matrix(hair_bone)
        .ok_or("missing hair world matrix")?
        .w_axis
        .y;

    assert!(
        y_after_step < y_after_reset,
        "dynamic rigid body should fall under gravity: before={y_after_reset}, after={y_after_step}"
    );

    player.reset_pose()?;
    let y_after_second_reset = player
        .world_matrix(hair_bone)
        .ok_or("missing hair world matrix")?
        .w_axis
        .y;
    assert!((y_after_second_reset - y_after_reset).abs() < 1e-4);
    Ok(())
}

#[test]
fn vmd_clip_evaluates_bones_morphs_and_vertex_morph_offsets() -> TestResult {
    let model = MmdModel::from_pmx_bytes(&build_test_pmx_bytes()?)?;
    let clip = model.load_vmd_bytes(&build_test_vmd_bytes()?)?;
    assert_eq!(clip.bone_track_count(), 1);
    assert_eq!(clip.morph_track_count(), 1);
    assert!((clip.duration_seconds() - 1.0).abs() < 1e-5);

    let mut player = model.instantiate();
    player.evaluate_frame(&clip, 15.0, 1.0 / 60.0)?;

    let mut skinning = [Mat4::IDENTITY; 2];
    player.copy_skinning_matrices(&mut skinning);
    assert!((skinning[0].w_axis.x - 1.5).abs() < 1e-3);

    assert!((player.morph_weights()[0] - 0.5).abs() < 1e-3);

    let base_positions = &model.parsed().geometry.positions;
    let mut morphed = vec![0.0; base_positions.len()];
    player.apply_vertex_morphs(&model, base_positions, &mut morphed);
    assert!((morphed[1] - 1.0).abs() < 1e-3);
    Ok(())
}

#[test]
fn vpd_pose_applies_bone_transforms_to_player() -> TestResult {
    let model = MmdModel::from_pmx_bytes(&build_test_pmx_bytes()?)?;
    let root_bone = model.find_bone("root").ok_or("missing root bone")?;

    let vpd = VpdParsedPose {
        format: "vpd",
        model_file: "test_model.osm".to_owned(),
        bone_count: 1,
        bones: vec![VpdBonePose {
            name: "root".to_owned(),
            translation: [2.0, 3.0, 4.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        }],
        diagnostics: Vec::new(),
    };
    let parsed_vpd = load_vpd_bytes(&export_vpd_pose(&vpd))?;

    let mut player = model.instantiate();
    player.apply_vpd(&model, &parsed_vpd)?;

    let root_world = player
        .world_matrix(root_bone)
        .ok_or("missing root world matrix")?;
    assert!((root_world.w_axis.x - 2.0).abs() < 1e-4);
    assert!((root_world.w_axis.y - 3.0).abs() < 1e-4);
    assert!((root_world.w_axis.z - 4.0).abs() < 1e-4);
    Ok(())
}

#[test]
fn invalid_asset_bytes_return_import_errors() -> TestResult {
    assert!(matches!(
        MmdModel::from_pmx_bytes(b"NOT_PMX"),
        Err(MmdError::Import(_))
    ));
    let model = MmdModel::from_pmx_bytes(&build_test_pmx_bytes()?)?;
    assert!(matches!(
        model.load_vmd_bytes(b"NOT_VMD"),
        Err(MmdError::Import(_))
    ));
    assert!(matches!(
        load_vpd_bytes(b"NOT_VPD"),
        Err(MmdError::Import(_))
    ));
    Ok(())
}

#[test]
fn myth_geometry_converts_lh_to_rh_and_syncs_morphs_and_skeleton() -> TestResult {
    let model = MmdModel::from_pmx_bytes(&build_test_pmx_bytes()?)?;
    assert!(matches!(
        model.to_myth_geometry_with_scale(0.0),
        Err(MmdError::InvalidGeometry(_))
    ));

    let mut myth_asset = model.to_myth_geometry()?;
    assert_eq!(myth_asset.materials.len(), 1);
    assert_eq!(myth_asset.submeshes.len(), 1);
    assert_eq!(myth_asset.submeshes[0].material_index, 0);
    assert_eq!(myth_asset.submeshes[0].index_range, 0..3);

    // Geometry advertises skinning defines automatically from joints + weights attributes.
    let defines = myth_asset.geometry.shader_defines();
    assert!(defines.get("HAS_POSITION").is_some());
    assert!(defines.get("HAS_NORMAL").is_some());
    assert!(defines.get("HAS_UV").is_some());
    assert!(defines.get("SUPPORT_SKINNING").is_some());

    // Position 1 was [1, 0, 0] in PMX -> [0.08, 0, 0] in Myth meters; normal [0, 0, 1] -> [0, 0, -1].
    let pos_attr = myth_asset
        .geometry
        .get_attribute("position")
        .ok_or("missing position")?;
    let p1 = pos_attr.read_vec3(1).ok_or("missing vertex 1")?;
    assert!((p1 - Vec3::new(MMD_TO_METERS, 0.0, 0.0)).length() < 1e-6);

    let nor_attr = myth_asset
        .geometry
        .get_attribute("normal")
        .ok_or("missing normal")?;
    let n0 = nor_attr.read_vec3(0).ok_or("missing normal 0")?;
    assert!((n0 - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6);

    // Triangle winding flips from PMX [0, 1, 2] (CW) to Myth [0, 2, 1] (CCW).
    let index_attr = myth_asset
        .geometry
        .index_attribute()
        .ok_or("missing index buffer")?;
    let index_bytes = index_attr.data.as_ref().ok_or("missing index bytes")?;
    let indices: &[u32] = bytemuck::cast_slice(index_bytes);
    assert_eq!(indices, &[0, 2, 1]);

    // Submesh geometry shares the same underlying vertex buffer ID and slices its own indices.
    let mut submesh = myth_asset
        .submesh_geometry(0)
        .ok_or("missing submesh geometry")?;
    let sub_index_attr = submesh
        .index_attribute()
        .ok_or("missing submesh index buffer")?;
    assert_eq!(sub_index_attr.count, 3);
    assert_eq!(
        submesh
            .get_attribute("position")
            .ok_or("missing submesh position")?
            .buffer
            .id(),
        pos_attr.buffer.id()
    );

    // Custom material wraps cleanly in myth_resources::Material and downcasts back.
    let wrapped = Material::from(myth_asset.materials.remove(0));
    assert!(wrapped.as_custom::<MmdToonMaterial>().is_some());
    assert!(wrapped.as_renderable().supports_extracted_rendering());

    // Evaluate VMD frame 15 (root X=+1.5, smile morph=0.5 with vertex 0 Y=+2.0) and sync into Myth.
    let clip = model.load_vmd_bytes(&build_test_vmd_bytes()?)?;
    let mut player = model.instantiate();
    player.evaluate_frame(&clip, 15.0, 1.0 / 60.0)?;

    let mut rig = MmdMythRig::from_geometry(&myth_asset);
    rig.sync_vertex_morphs(&model, &player, &mut submesh);
    let morphed_v0 = submesh
        .get_attribute("position")
        .ok_or("missing morphed position")?
        .read_vec3(0)
        .ok_or("missing morphed v0")?;
    let expected_y = 2.0 * 0.5 * MMD_TO_METERS;
    assert!((morphed_v0.y - expected_y).abs() < 1e-4);

    let mut skeleton = Skeleton::new(
        "mmd_test",
        Vec::new(),
        vec![Affine3A::IDENTITY; model.bone_count()],
        0,
    );
    skeleton.joint_matrices = mani_mmd::myth_resources::buffer::CpuBuffer::new(
        vec![Mat4::IDENTITY; model.bone_count()],
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        Some("test_joints"),
    );
    rig.sync_skeleton_matrices(&player, &mut skeleton);
    let expected_root_x = 1.5 * MMD_TO_METERS;
    assert!((skeleton.joint_matrices.read()[0].w_axis.x - expected_root_x).abs() < 1e-4);

    // Calling sync again with the same pose skips redundant buffer version bumps.
    let version_after_first = skeleton.joint_matrices.version();
    rig.sync_skeleton_matrices(&player, &mut skeleton);
    assert_eq!(skeleton.joint_matrices.version(), version_after_first);

    // Verify S * M * S^-1 preserves Z translation sign flip.
    let pmx_z = Mat4::from_translation(Vec3::new(0.0, 0.0, 10.0));
    let myth_z = pmx_skinning_matrix_to_myth(pmx_z, MMD_TO_METERS);
    assert!((myth_z.w_axis.z + 10.0 * MMD_TO_METERS).abs() < 1e-6);
    Ok(())
}
