//! Describes the machine a run was recorded on, since latency depends on it.

use std::fs;
use std::process::Command;

/// Such as `linux-x86_64, AMD EPYC 7763 64-Core Processor, NVIDIA A10G`. Leaves out what it can't
/// find. For a VLM server on another machine, this still describes the one running streamdiff.
pub(crate) fn hardware_info() -> String {
    let mut parts = vec![format!(
        "{}-{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    )];
    parts.extend(cpu());
    parts.extend(nvidia_gpus());
    parts.join(", ")
}

/// Files from older versions only have the OS and architecture, so that's all they're compared by.
pub(crate) fn same_hardware(a: &str, b: &str) -> bool {
    match (a.split_once(", "), b.split_once(", ")) {
        (Some(_), Some(_)) => a == b,
        (a_parts, b_parts) => a_parts.map_or(a, |p| p.0) == b_parts.map_or(b, |p| p.0),
    }
}

fn cpu() -> Option<String> {
    let name = match std::env::consts::OS {
        "macos" => {
            let out = Command::new("/usr/sbin/sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .ok()?;
            String::from_utf8(out.stdout).ok()?
        }
        "linux" => fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|text| linux_cpu(&text))
            // ARM boards such as Jetson give their name here instead.
            .or_else(|| fs::read_to_string("/proc/device-tree/model").ok())?,
        "windows" => std::env::var("PROCESSOR_IDENTIFIER").ok()?,
        _ => return None,
    };
    let name = name.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    (!name.is_empty()).then(|| name.to_string())
}

fn linux_cpu(cpuinfo: &str) -> Option<String> {
    field(cpuinfo, "model name")
}

/// Read from the Linux driver's own files, because `nvidia-smi` can hang when a GPU is in trouble.
fn nvidia_gpus() -> Vec<String> {
    let Ok(gpus) = fs::read_dir("/proc/driver/nvidia/gpus") else {
        return Vec::new();
    };
    let mut names: Vec<String> = gpus
        .flatten()
        .filter_map(|gpu| fs::read_to_string(gpu.path().join("information")).ok())
        .filter_map(|text| nvidia_gpu(&text))
        .collect();
    names.sort();
    names
}

fn nvidia_gpu(information: &str) -> Option<String> {
    field(information, "Model")
}

/// The first `name : value` line with this name.
fn field(text: &str, name: &str) -> Option<String> {
    text.lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_machines_cpu_is_named() {
        let platform = format!("{}-{}, ", std::env::consts::OS, std::env::consts::ARCH);
        let info = hardware_info();
        assert!(info.len() > platform.len(), "{info}");
        assert!(info.starts_with(&platform), "{info}");
    }

    #[test]
    fn reads_the_first_cpu_from_cpuinfo() {
        let text = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel\t\t: 1\nmodel name\t: AMD EPYC 7763 64-Core Processor\n\nprocessor\t: 1\nmodel name\t: other\n";
        assert_eq!(
            linux_cpu(text).as_deref(),
            Some("AMD EPYC 7763 64-Core Processor")
        );
        // ARM kernels leave the name out.
        assert_eq!(linux_cpu("processor\t: 0\nCPU part\t: 0xd0c\n"), None);
    }

    #[test]
    fn reads_the_gpu_from_the_nvidia_driver() {
        let text = "Model: \t\t NVIDIA A10G\nIRQ:   \t\t 24\nGPU UUID: \t GPU-1\n";
        assert_eq!(nvidia_gpu(text).as_deref(), Some("NVIDIA A10G"));
        assert_eq!(nvidia_gpu("IRQ: 24\n"), None);
    }

    #[test]
    fn older_files_are_only_compared_by_os_and_architecture() {
        let (m3, m4) = ("macos-aarch64, Apple M3 Pro", "macos-aarch64, Apple M4");
        assert!(same_hardware(m3, m3));
        assert!(!same_hardware(m3, m4));
        assert!(!same_hardware(m3, "macos-aarch64, Apple M3 Pro, GPU"));
        for (a, b) in [(m3, "macos-aarch64"), ("macos-aarch64", m3)] {
            assert!(same_hardware(a, b));
        }
        assert!(!same_hardware(m3, "linux-aarch64"));
    }
}
