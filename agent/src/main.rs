#[cfg(target_os = "linux")]
mod cgroup;
#[cfg(windows)]
mod job;
#[cfg(any(windows, target_os = "linux"))]
mod quota;
#[cfg(any(windows, target_os = "linux"))]
mod stop;
#[cfg(any(windows, target_os = "linux"))]
mod supervise;

use serde_json::{json, Value};
use std::io::{self, Write};
use std::process::ExitCode;
use sysinfo::{System, MINIMUM_CPU_UPDATE_INTERVAL};

#[cfg(feature = "nvml")]
fn gpu_inventory() -> Value {
    use nvml_wrapper::{enum_wrappers::device::TemperatureSensor, Nvml};

    let result = Nvml::init().and_then(|nvml| {
        let count = nvml.device_count()?;
        let mut devices = Vec::new();
        for index in 0..count {
            let device = match nvml.device_by_index(index) {
                Ok(device) => device,
                Err(error) => {
                    devices.push(json!({"index": index, "status": "unavailable", "reason": error.to_string()}));
                    continue;
                }
            };
            let memory = device.memory_info().ok();
            devices.push(json!({
                "index": index, "status": "detected", "vendor": "NVIDIA",
                "model": device.name().ok(), "backend": "cuda",
                "vram_total_bytes": memory.as_ref().map(|m| m.total),
                "vram_free_bytes": memory.as_ref().map(|m| m.free),
                "power_mw": device.power_usage().ok(),
                "temperature_c": device.temperature(TemperatureSensor::Gpu).ok(),
                "utilization_percent": device.utilization_rates().ok().map(|u| u.gpu)
            }));
        }
        Ok(devices)
    });
    match result {
        Ok(devices) => json!({"source": "nvml", "status": "ok", "devices": devices}),
        Err(error) => json!({"source": "nvml", "status": "unavailable", "reason": error.to_string(), "devices": []}),
    }
}

#[cfg(not(feature = "nvml"))]
fn gpu_inventory() -> Value {
    json!({"source": "nvml", "status": "disabled", "devices": []})
}

fn inventory() -> io::Result<Value> {
    let mut system = System::new();
    system.refresh_cpu_all();
    std::thread::sleep(MINIMUM_CPU_UPDATE_INTERVAL);
    system.refresh_cpu_usage();
    system.refresh_memory();
    let cpu = system.cpus().first().ok_or_else(|| io::Error::other("CPU unavailable"))?;
    let total = system.total_memory();
    let available = system.available_memory();
    if total == 0 || available > total {
        return Err(io::Error::other("RAM unavailable"));
    }
    Ok(json!({
        "schema_version": 1,
        "cpu": {"model": cpu.brand(), "architecture": std::env::consts::ARCH,
                "physical_cores": system.physical_core_count(), "logical_cores": system.cpus().len(),
                "utilization_percent": system.global_cpu_usage()},
        "ram": {"total_bytes": total, "available_bytes": available,
                "occupied_percent": 100.0 * (total - available) as f64 / total as f64},
        "gpu": gpu_inventory()
    }))
}

#[cfg(any(windows, target_os = "linux"))]
fn supervise() -> ExitCode {
    match supervise::superviser() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => refuse(e.code, &e.message),
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn supervise() -> ExitCode {
    refuse("E_UNSUPPORTED", "confinement non pris en charge sur cet OS")
}

fn refuse(code: &str, message: &str) -> ExitCode {
    println!("{}", json!({"event": "error", "id": null, "code": code, "message": message}));
    ExitCode::from(2)
}

/// Sans argument : inventaire. `supervise` : lancement de workers sous quotas (voir `README.md`).
fn main() -> io::Result<ExitCode> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => print_inventory().map(|()| ExitCode::SUCCESS),
        [mode] if mode == "supervise" => Ok(supervise()),
        #[cfg(target_os = "linux")] // processus gardien, lancé par `supervise` seulement
        [mode, racine, prefixe] if mode == "garde" => {
            cgroup::garder(racine.as_ref(), &prefixe.to_string_lossy()).map(|()| ExitCode::SUCCESS)
        }
        _ => Ok(refuse("E_MALFORMED", "usage : p2pinfer-agent [supervise]")),
    }
}

fn print_inventory() -> io::Result<()> {
    let report = inventory()?;
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &report)?;
    writeln!(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_has_units_and_explicit_gpu_status() {
        let report = inventory().unwrap();
        assert_eq!(report["schema_version"], 1);
        assert!(report["cpu"]["logical_cores"].as_u64().unwrap() >= 1);
        let ram = &report["ram"];
        assert!(ram["available_bytes"].as_u64().unwrap() <= ram["total_bytes"].as_u64().unwrap());
        assert!((0.0..=100.0).contains(&ram["occupied_percent"].as_f64().unwrap()));
        assert!(report["gpu"]["devices"].is_array());
        #[cfg(not(feature = "nvml"))]
        assert_eq!(report["gpu"]["status"], "disabled");
        #[cfg(feature = "nvml")]
        assert!(matches!(report["gpu"]["status"].as_str(), Some("ok" | "unavailable")));
    }
}
