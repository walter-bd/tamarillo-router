// Compiles cuda/engine.cu with nvcc into a static library linked into the Rust binary.
// CUDA_ARCH overrides the target (default sm_75 = GTX 16 / RTX 20); CUDA_PATH adds <path>/lib64.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_75".into());
    let nvcc = env::var("CUDA_PATH").map(|p| format!("{p}/bin/nvcc")).unwrap_or_else(|_| "nvcc".into());
    let obj = out.join("engine.o");
    let status = Command::new(&nvcc)
        .args(["-O3", &format!("-arch={arch}"), "-std=c++17", "-Xcompiler", "-fPIC", "-c", "cuda/engine.cu", "-o"])
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {nvcc}: {e}"));
    assert!(status.success(), "nvcc failed");
    let status = Command::new("ar").arg("crs").arg(out.join("libengine.a")).arg(&obj).status().expect("failed to run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=engine");
    if let Ok(p) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={p}/lib64");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed=cuda/engine.cu");
    println!("cargo:rerun-if-changed=cuda/engine.h");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
}
