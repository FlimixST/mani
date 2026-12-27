use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use mani_core::Version;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::builtin::register_builtins;
use crate::error::ShaderError;
use crate::reflect::{ShaderReflection, validate_and_reflect};

type ShaderCacheKey = (ShaderId, Version, u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderId(u64);

impl ShaderId {
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub id: ShaderId,
    pub version: Version,
    pub wgsl: String,
    pub reflection: ShaderReflection,
    pub variant_hash: u64,
}

#[derive(Debug, Clone)]
struct ShaderEntry {
    name: String,
    source: String,
    file_path: Option<PathBuf>,
    modified: Option<SystemTime>,
    version: Version,
}

/// Central WGSL shader registry supporting `#import` deduplication, `#ifdef`/`#ifndef`
/// specialization, CPU-side `naga` validation, and optional file-based hot-reload.
#[derive(Debug)]
pub struct ShaderRegistry {
    modules: FxHashMap<String, String>,
    shaders: FxHashMap<ShaderId, ShaderEntry>,
    compiled_cache: Mutex<FxHashMap<ShaderCacheKey, Arc<CompiledShader>>>,
    module_cache: Mutex<FxHashMap<ShaderCacheKey, Arc<wgpu::ShaderModule>>>,
    next_id: u64,
}

impl Default for ShaderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            modules: FxHashMap::default(),
            shaders: FxHashMap::default(),
            compiled_cache: Mutex::new(FxHashMap::default()),
            module_cache: Mutex::new(FxHashMap::default()),
            next_id: 1,
        };
        register_builtins(&mut reg);
        reg
    }

    /// Registers a reusable WGSL module importable via `// #import "<name>"`.
    pub fn register_module(&mut self, name: impl Into<String>, source: impl Into<String>) {
        self.modules.insert(name.into(), source.into());
        self.clear_caches();
    }

    pub fn register_source(
        &mut self,
        name: impl Into<String>,
        source: impl Into<String>,
    ) -> ShaderId {
        let id = ShaderId(self.next_id);
        self.next_id += 1;
        self.shaders.insert(
            id,
            ShaderEntry {
                name: name.into(),
                source: source.into(),
                file_path: None,
                modified: None,
                version: Version::INITIAL.next(),
            },
        );
        id
    }

    pub fn register_file(&mut self, path: impl Into<PathBuf>) -> Result<ShaderId, ShaderError> {
        let path = path.into();
        let source = std::fs::read_to_string(&path)?;
        let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        let name = path.display().to_string();

        let id = ShaderId(self.next_id);
        self.next_id += 1;
        self.shaders.insert(
            id,
            ShaderEntry {
                name,
                source,
                file_path: Some(path),
                modified,
                version: Version::INITIAL.next(),
            },
        );
        Ok(id)
    }

    pub fn update_source(
        &mut self,
        id: ShaderId,
        source: impl Into<String>,
    ) -> Result<Version, ShaderError> {
        let entry = self.shaders.get_mut(&id).ok_or(ShaderError::NotFound)?;
        entry.source = source.into();
        entry.version = entry.version.next();
        let version = entry.version;
        self.evict_shader_cache(id);
        Ok(version)
    }

    /// Checks file-backed shaders for disk modifications and returns IDs that changed.
    pub fn reload_modified_files(&mut self) -> Result<Vec<ShaderId>, ShaderError> {
        let mut reloaded = Vec::new();
        for (&id, entry) in &mut self.shaders {
            let Some(ref path) = entry.file_path else {
                continue;
            };
            let current_mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
            if current_mtime.is_some() && current_mtime != entry.modified {
                entry.source = std::fs::read_to_string(path)?;
                entry.modified = current_mtime;
                entry.version = entry.version.next();
                reloaded.push(id);
            }
        }
        for &id in &reloaded {
            self.evict_shader_cache(id);
        }
        Ok(reloaded)
    }

    pub fn version(&self, id: ShaderId) -> Option<Version> {
        self.shaders.get(&id).map(|e| e.version)
    }

    /// Preprocesses `#import` / `#ifdef` directives, validates with `naga`, and reflects bindings.
    /// Results are cached per `(id, version, variant_hash)`.
    pub fn compile_cached(
        &self,
        id: ShaderId,
        defines: &[&str],
    ) -> Result<Arc<CompiledShader>, ShaderError> {
        let entry = self.shaders.get(&id).ok_or(ShaderError::NotFound)?;
        let variant_hash = hash_variant(id, entry.version, defines);
        let cache_key = (id, entry.version, variant_hash);

        {
            let cache = self
                .compiled_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = cache.get(&cache_key) {
                return Ok(Arc::clone(existing));
            }
        }

        let wgsl = self.preprocess_entry(entry, defines)?;
        let reflection = validate_and_reflect(&wgsl)?;
        let compiled = Arc::new(CompiledShader {
            id,
            version: entry.version,
            wgsl,
            reflection,
            variant_hash,
        });

        let mut cache = self
            .compiled_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.insert(cache_key, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Preprocesses `#import` / `#ifdef` directives, validates with `naga`, and reflects bindings.
    pub fn compile(&self, id: ShaderId, defines: &[&str]) -> Result<CompiledShader, ShaderError> {
        self.compile_cached(id, defines)
            .map(|compiled| (*compiled).clone())
    }

    /// Returns a cached `wgpu::ShaderModule` for `(id, version, defines)`, skipping duplicate
    /// CPU-side `naga` reflection when creating the GPU module.
    pub fn get_or_create_wgpu_module(
        &self,
        device: &wgpu::Device,
        id: ShaderId,
        defines: &[&str],
    ) -> Result<Arc<wgpu::ShaderModule>, ShaderError> {
        let entry = self.shaders.get(&id).ok_or(ShaderError::NotFound)?;
        let variant_hash = hash_variant(id, entry.version, defines);
        let cache_key = (id, entry.version, variant_hash);

        {
            let cache = self
                .module_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = cache.get(&cache_key) {
                return Ok(Arc::clone(existing));
            }
        }

        let cached_compiled = {
            let cache = self
                .compiled_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.get(&cache_key).cloned()
        };
        let owned_wgsl;
        let wgsl_src: &str = match &cached_compiled {
            Some(compiled) => compiled.wgsl.as_str(),
            None => {
                owned_wgsl = self.preprocess_entry(entry, defines)?;
                owned_wgsl.as_str()
            }
        };

        let module = Arc::new(device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry.name.as_str()),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        }));

        let mut cache = self
            .module_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.insert(cache_key, Arc::clone(&module));
        Ok(module)
    }

    /// Compiles a shader and creates a `wgpu::ShaderModule` ready for pipeline creation.
    pub fn create_wgpu_module(
        &self,
        device: &wgpu::Device,
        id: ShaderId,
        defines: &[&str],
    ) -> Result<(wgpu::ShaderModule, CompiledShader), ShaderError> {
        let compiled = self.compile_cached(id, defines)?;
        let label = self.shaders.get(&id).map(|e| e.name.as_str());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(compiled.wgsl.as_str().into()),
        });
        Ok((module, (*compiled).clone()))
    }

    fn clear_caches(&mut self) {
        self.compiled_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.module_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn evict_shader_cache(&mut self, id: ShaderId) {
        self.compiled_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(cached_id, _, _), _| cached_id != id);
        self.module_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|&(cached_id, _, _), _| cached_id != id);
    }

    fn preprocess_entry(
        &self,
        entry: &ShaderEntry,
        defines: &[&str],
    ) -> Result<String, ShaderError> {
        let mut included = FxHashSet::default();
        let mut stack = Vec::new();
        let mut out = String::with_capacity(entry.source.len());
        self.expand_source(
            &entry.name,
            &entry.source,
            defines,
            &mut included,
            &mut stack,
            &mut out,
        )?;
        Ok(out)
    }

    fn expand_source<'a>(
        &'a self,
        source_name: &str,
        source: &'a str,
        defines: &[&str],
        included: &mut FxHashSet<&'a str>,
        stack: &mut Vec<&'a str>,
        out: &mut String,
    ) -> Result<(), ShaderError> {
        // Stack of (parent_active, branch_active, seen_else).
        let mut cond_stack: Vec<(bool, bool, bool)> = Vec::new();

        for (line_idx, raw_line) in source.lines().enumerate() {
            let trimmed = raw_line.trim();
            let line_no = line_idx + 1;

            if let Some(name) = parse_directive_ident(trimmed, "// #ifdef ") {
                let parent_active = cond_stack.last().is_none_or(|&(_, a, _)| a);
                let active = parent_active && defines.contains(&name);
                cond_stack.push((parent_active, active, false));
                continue;
            }
            if let Some(name) = parse_directive_ident(trimmed, "// #ifndef ") {
                let parent_active = cond_stack.last().is_none_or(|&(_, a, _)| a);
                let active = parent_active && !defines.contains(&name);
                cond_stack.push((parent_active, active, false));
                continue;
            }
            if trimmed == "// #else" {
                let Some((parent_active, active, seen_else)) = cond_stack.last_mut() else {
                    return Err(ShaderError::UnmatchedDirective {
                        source_name: source_name.to_owned(),
                        line: line_no,
                    });
                };
                if *seen_else {
                    return Err(ShaderError::UnmatchedDirective {
                        source_name: source_name.to_owned(),
                        line: line_no,
                    });
                }
                *seen_else = true;
                *active = *parent_active && !*active;
                continue;
            }
            if trimmed == "// #endif" {
                if cond_stack.pop().is_none() {
                    return Err(ShaderError::UnmatchedDirective {
                        source_name: source_name.to_owned(),
                        line: line_no,
                    });
                }
                continue;
            }

            let is_active = cond_stack.last().is_none_or(|&(_, a, _)| a);
            if !is_active {
                continue;
            }

            if let Some(import_name) = parse_import(trimmed) {
                if stack.contains(&import_name) {
                    return Err(ShaderError::IncludeCycle {
                        name: import_name.to_owned(),
                    });
                }
                // Automatic pragma-once deduplication prevents duplicate WGSL declarations.
                if !included.insert(import_name) {
                    continue;
                }
                let module_src =
                    self.modules
                        .get(import_name)
                        .ok_or_else(|| ShaderError::MissingImport {
                            name: import_name.to_owned(),
                        })?;
                stack.push(import_name);
                self.expand_source(import_name, module_src, defines, included, stack, out)?;
                stack.pop();
                continue;
            }

            out.push_str(raw_line);
            out.push('\n');
        }

        if !cond_stack.is_empty() {
            return Err(ShaderError::UnmatchedDirective {
                source_name: source_name.to_owned(),
                line: source.lines().count(),
            });
        }
        Ok(())
    }
}

fn parse_directive_ident<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(prefix)?.trim();
    if rest.is_empty() { None } else { Some(rest) }
}

fn parse_import(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("// #import ")?.trim();
    let inner = rest.strip_prefix('"')?.strip_suffix('"')?;
    if inner.is_empty() { None } else { Some(inner) }
}

fn hash_variant(id: ShaderId, version: Version, defines: &[&str]) -> u64 {
    let mut hasher = FxHasher::default();
    id.hash(&mut hasher);
    version.hash(&mut hasher);
    match defines {
        [] => {}
        [single] => single.hash(&mut hasher),
        _ => {
            let mut sorted: Vec<&str> = defines.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            for d in sorted {
                d.hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_deduplicate_diamond_graphs_and_ifdef_specializes() {
        let mut reg = ShaderRegistry::new();
        reg.register_module("base", "const GAIN: f32 = 2.0;");
        reg.register_module(
            "left",
            "// #import \"base\"\nfn left_val() -> f32 { return GAIN; }",
        );
        reg.register_module(
            "right",
            "// #import \"base\"\nfn right_val() -> f32 { return GAIN; }",
        );

        let id = reg.register_source(
            "test_shader",
            r#"
// #import "left"
// #import "right"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
// #ifdef DOUBLE_BRIGHT
    let v = left_val() + right_val();
// #else
    let v = left_val();
// #endif
    return vec4<f32>(v, v, v, 1.0);
}
"#,
        );

        let a = reg.compile(id, &[]).unwrap();
        let b = reg.compile(id, &["DOUBLE_BRIGHT"]).unwrap();
        assert_ne!(a.variant_hash, b.variant_hash);
        assert!(b.wgsl.contains("left_val() + right_val()"));
        assert!(!a.wgsl.contains("left_val() + right_val()"));
    }

    #[test]
    fn import_cycle_returns_error() {
        let mut reg = ShaderRegistry::new();
        reg.register_module("a", "// #import \"b\"");
        reg.register_module("b", "// #import \"a\"");
        let id = reg.register_source("root", "// #import \"a\"");
        assert!(matches!(
            reg.compile(id, &[]),
            Err(ShaderError::IncludeCycle { .. })
        ));
    }

    #[test]
    fn compile_cached_reuses_arc_and_invalidates_on_update() {
        let mut reg = ShaderRegistry::new();
        let id = reg.register_source(
            "cached_shader",
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        );

        let first = reg.compile_cached(id, &[]).unwrap();
        let second = reg.compile_cached(id, &[]).unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        reg.update_source(
            id,
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.5); }",
        )
        .unwrap();
        let third = reg.compile_cached(id, &[]).unwrap();
        assert!(!Arc::ptr_eq(&first, &third));
        assert!(third.wgsl.contains("0.5"));
    }
}
