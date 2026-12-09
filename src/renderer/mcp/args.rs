//! Typed access to tool arguments with uniform error messages.

use serde_json::{Map, Value};

pub(super) type ArgResult<T> = Result<T, String>;

fn present<'a>(args: &'a Value, key: &str) -> Option<&'a Value> {
    args.get(key).filter(|v| !v.is_null())
}

pub(super) fn f64_opt(args: &Value, key: &str) -> ArgResult<Option<f64>> {
    match present(args, key) {
        None => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() => Ok(Some(x)),
            _ => Err(format!("`{key}` must be a finite number")),
        },
    }
}

pub(super) fn f32_opt(args: &Value, key: &str) -> ArgResult<Option<f32>> {
    Ok(f64_opt(args, key)?.map(|x| x as f32))
}

pub(super) fn f32_or(args: &Value, key: &str, default: f32) -> ArgResult<f32> {
    Ok(f32_opt(args, key)?.unwrap_or(default))
}

pub(super) fn f32_req(args: &Value, key: &str) -> ArgResult<f32> {
    f32_opt(args, key)?.ok_or_else(|| format!("`{key}` is required"))
}

/// Integers may arrive as `5` or `5.0`; negatives and fractions are rejected.
pub(super) fn u64_opt(args: &Value, key: &str) -> ArgResult<Option<u64>> {
    match present(args, key) {
        None => Ok(None),
        Some(v) => {
            if let Some(u) = v.as_u64() {
                return Ok(Some(u));
            }
            match v.as_f64() {
                Some(x) if x >= 0.0 && x.fract() == 0.0 && x < u64::MAX as f64 => {
                    Ok(Some(x as u64))
                }
                _ => Err(format!("`{key}` must be a non-negative integer")),
            }
        }
    }
}

pub(super) fn u64_req(args: &Value, key: &str) -> ArgResult<u64> {
    u64_opt(args, key)?.ok_or_else(|| format!("`{key}` is required"))
}

pub(super) fn usize_or(args: &Value, key: &str, default: usize) -> ArgResult<usize> {
    Ok(u64_opt(args, key)?.map(|u| u as usize).unwrap_or(default))
}

pub(super) fn bool_or(args: &Value, key: &str, default: bool) -> ArgResult<bool> {
    match present(args, key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("`{key}` must be a boolean")),
    }
}

pub(super) fn str_opt<'a>(args: &'a Value, key: &str) -> ArgResult<Option<&'a str>> {
    match present(args, key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a string")),
    }
}

pub(super) fn str_req<'a>(args: &'a Value, key: &str) -> ArgResult<&'a str> {
    str_opt(args, key)?.ok_or_else(|| format!("`{key}` is required"))
}

pub(super) fn obj_opt<'a>(args: &'a Value, key: &str) -> ArgResult<Option<&'a Map<String, Value>>> {
    match present(args, key) {
        None => Ok(None),
        Some(v) => v
            .as_object()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be an object")),
    }
}

pub(super) fn obj_req<'a>(args: &'a Value, key: &str) -> ArgResult<&'a Map<String, Value>> {
    obj_opt(args, key)?.ok_or_else(|| format!("`{key}` is required"))
}

/// Optional xy centre; both or neither.
pub(super) fn center_xy(args: &Value) -> ArgResult<Option<(f32, f32)>> {
    match (f32_opt(args, "x")?, f32_opt(args, "y")?) {
        (Some(x), Some(y)) => Ok(Some((x, y))),
        (None, None) => Ok(None),
        _ => Err("`x` and `y` must be given together".into()),
    }
}

/// Keys the tool schema does not declare — surfaced as an error so a typo
/// never silently becomes a no-op.
pub(super) fn unknown_keys(args: &Value, schema: &Value) -> Vec<String> {
    let Some(obj) = args.as_object() else {
        return Vec::new();
    };
    let declared = schema
        .get("properties")
        .and_then(Value::as_object)
        .map(|p| p.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    obj.keys()
        .filter(|k| !declared.contains(k))
        .cloned()
        .collect()
}
