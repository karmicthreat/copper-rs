fn main() {
    cu29_build::setup();
    println!("cargo::rustc-check-cfg=cfg(cu_shuttle)");
}
