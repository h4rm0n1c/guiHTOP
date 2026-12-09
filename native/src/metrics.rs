use serde_json::{Value, json};
#[cfg(any(test, target_os = "linux"))]
use std::cmp::Reverse;
use std::{collections::HashMap, time::Instant};

pub(super) const MIB: u64 = 1024 * 1024;
pub(super) type GpuHolders = HashMap<String, Value>;

#[derive(Default)]
pub struct Counters {
    cpu: HashMap<String, (u64, u64)>,
    io: HashMap<String, (u64, u64)>,
    disk_busy_ms: HashMap<String, u64>,
    last: Option<Instant>,
}

fn percent(used: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    ((used.min(total) as f64 / total as f64) * 1000.0).round() / 10.0
}

fn number(value: &str) -> Option<f64> {
    value.trim().parse::<f64>().ok().filter(|n| n.is_finite())
}

pub(super) fn gpu_csv_reading(
    index: usize,
    name: &str,
    util: &str,
    used: &str,
    total: &str,
    temp: &str,
) -> Value {
    gpu_reading(
        index,
        name,
        number(util),
        number(used),
        number(total),
        number(temp),
    )
}

pub(super) fn gpu_reading(
    index: usize,
    name: &str,
    util: Option<f64>,
    used_mib: Option<f64>,
    total_mib: Option<f64>,
    temp: Option<f64>,
) -> Value {
    let name = name
        .strip_prefix("NVIDIA")
        .filter(|suffix| suffix.starts_with(char::is_whitespace))
        .map(str::trim_start)
        .filter(|value| !value.is_empty())
        .unwrap_or(name);
    json!({"index": index, "name": name, "util": util,
        "memUsed": used_mib.map(mib_to_bytes), "memTotal": total_mib.map(mib_to_bytes), "temp": temp})
}

fn mib_to_bytes(value: f64) -> f64 {
    value * MIB as f64
}

#[cfg(any(test, target_os = "linux"))]
pub(super) fn gpu_holder_rank(pid: u32, memory: Option<f64>) -> (f64, Reverse<u32>) {
    (memory.unwrap_or(-1.0), Reverse(pid))
}

#[cfg(any(test, target_os = "linux"))]
pub(super) fn gpu_holder(pid: u32, path: &str, memory: Option<f64>) -> Value {
    let program = path.rsplit('/').next().unwrap_or(path);
    json!({"pid": pid, "program": program, "vram": memory.map(mib_to_bytes)})
}

#[cfg(test)]
pub(super) fn parse_gpu_holders(output: &str) -> GpuHolders {
    let mut holders = HashMap::new();
    for row in output.lines() {
        let fields: Vec<_> = row.splitn(4, ',').map(str::trim).collect();
        if let [uuid, pid, memory, path] = fields.as_slice()
            && let Ok(pid) = pid.parse::<u32>()
        {
            let memory = number(memory);
            let rank = gpu_holder_rank(pid, memory);
            let slot = holders
                .entry(*uuid)
                .or_insert(((-1.0, Reverse(u32::MAX)), Value::Null));
            if rank > slot.0 {
                *slot = (rank, gpu_holder(pid, path, memory));
            }
        }
    }
    holders
        .into_iter()
        .map(|(uuid, (_, holder))| (uuid.to_owned(), holder))
        .collect()
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn disk_statistics_device(name: &str) -> bool {
    ["sd", "vd", "xvd", "hd"].iter().any(|prefix| {
        name.strip_prefix(prefix).is_some_and(|suffix| {
            !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_lowercase())
        })
    }) || ["mmcblk", "md"]
        .iter()
        .any(|prefix| name.strip_prefix(prefix).is_some_and(digits))
        || name
            .strip_prefix("nvme")
            .and_then(|suffix| suffix.split_once('n'))
            .is_some_and(|(controller, namespace)| digits(controller) && digits(namespace))
}

fn base_disk(name: &str) -> &str {
    let base = name.trim_end_matches(|ch: char| ch.is_ascii_digit());
    if base.len() == name.len() {
        return name;
    }
    if let Some(device) = base.strip_suffix('p')
        && (device.starts_with("nvme") || device.starts_with("mmcblk"))
        && disk_statistics_device(device)
    {
        return device;
    }
    if (base.starts_with("sd")
        || base.starts_with("vd")
        || base.starts_with("xvd")
        || base.starts_with("hd"))
        && disk_statistics_device(base)
    {
        return base;
    }
    name
}

#[derive(Default)]
struct DiskCapacity {
    total: u64,
    used: u64,
    mount: String,
    largest_partition: Option<u64>,
}

fn disk_capacities<'a>(rows: impl Iterator<Item = &'a str>) -> HashMap<&'a str, DiskCapacity> {
    let mut capacities: HashMap<_, DiskCapacity> = HashMap::new();
    for row in rows {
        let parts: Vec<_> = row.split_whitespace().collect();
        let [device, total, used, _, _, mount @ ..] = parts.as_slice() else {
            continue;
        };
        let (Some(name), Ok(total), Ok(used)) = (
            device.strip_prefix("/dev/"),
            total.parse::<u64>(),
            used.parse::<u64>(),
        ) else {
            continue;
        };
        if mount.is_empty() {
            continue;
        }
        let capacity = capacities.entry(base_disk(name)).or_default();
        capacity.total = capacity.total.saturating_add(total);
        capacity.used = capacity.used.saturating_add(used);
        if capacity
            .largest_partition
            .is_none_or(|largest| total > largest)
        {
            capacity.largest_partition = Some(total);
            capacity.mount = mount.join(" ");
        }
    }
    capacities
}

pub fn parse(
    host: &str,
    ts: u64,
    frame: &str,
    previous: &mut Counters,
    holders: Option<&GpuHolders>,
) -> Option<Value> {
    let mut sections: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut section = "";
    for line in frame.lines() {
        if let Some(name) = line
            .strip_prefix("===")
            .and_then(|line| line.strip_suffix("==="))
        {
            section = name;
        } else {
            sections.entry(section).or_default().push(line);
        }
    }
    let rows = |name| sections.get(name).into_iter().flatten().copied();
    let now = Instant::now();
    let elapsed = previous
        .last
        .map_or(0.0, |then| now.duration_since(then).as_secs_f64());
    let mut next = Counters {
        last: Some(now),
        ..Default::default()
    };

    let mut aggregate = None;
    let mut cores = Vec::new();
    for row in rows("STAT") {
        let mut fields = row.split_whitespace();
        let Some(label) = fields.next().filter(|label| label.starts_with("cpu")) else {
            continue;
        };
        let Ok(values) = fields.map(str::parse::<u64>).collect::<Result<Vec<_>, _>>() else {
            continue;
        };
        if values.len() < 4 {
            continue;
        }
        let total: u64 = values.iter().sum();
        let idle = values[3] + values.get(4).copied().unwrap_or(0);
        next.cpu.insert(label.to_owned(), (total, idle));
        let usage = previous
            .cpu
            .get(label)
            .map_or(0.0, |&(before, idle_before)| {
                let delta = total.saturating_sub(before);
                percent(
                    delta.saturating_sub(idle.saturating_sub(idle_before)),
                    delta,
                )
            });
        if label == "cpu" {
            aggregate = Some(usage);
        } else {
            cores.push(usage);
        }
    }

    if previous.cpu.len() != next.cpu.len() {
        cores.fill(0.0);
    }
    let memory: HashMap<&str, u64> = rows("MEM")
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            Some((key, value.split_whitespace().next()?.parse().ok()?))
        })
        .collect();
    let mem = |key| *memory.get(key).unwrap_or(&0);
    let total = mem("MemTotal");
    let free = mem("MemFree");
    let buffers = mem("Buffers");
    let cached = mem("Cached") + mem("SReclaimable");
    let available = memory
        .get("MemAvailable")
        .copied()
        .unwrap_or(free + buffers + cached);
    let used = total.saturating_sub(available);
    let swap_total = mem("SwapTotal");
    let swap_free = mem("SwapFree");
    let swap_used = swap_total.saturating_sub(swap_free);

    let mut io = |kind: &str, name: &str, counters: (u64, u64), scale: f64| {
        let key = format!("{kind}:{name}");
        let before = previous.io.get(&key);
        let rate = |current: u64, old| {
            if elapsed > 0.0 {
                current.saturating_sub(old) as f64 / elapsed * scale
            } else {
                0.0
            }
        };
        let rates = before.map_or((0.0, 0.0), |&(a, b)| {
            (rate(counters.0, a), rate(counters.1, b))
        });
        next.io.insert(key, counters);
        rates
    };
    let counter = |value: Option<&&str>| value.and_then(|value| value.parse::<u64>().ok());

    let network: Vec<Value> = rows("NET")
        .filter_map(|line| {
            let (name, rest) = line.split_once(':')?;
            let name = name.trim();
            if name == "lo" {
                return None;
            }
            let values: Vec<_> = rest.split_whitespace().collect();
            let rx_bytes = counter(values.first())?;
            let tx_bytes = counter(values.get(8))?;
            let (rx, tx) = io("net", name, (rx_bytes, tx_bytes), 1.0);
            Some(
                json!({"name": name, "rxBps": rx.round(), "txBps": tx.round(),
                "rxBytes": rx_bytes, "txBytes": tx_bytes,
                "rxPkts": counter(values.get(1)).unwrap_or_default(),
                "txPkts": counter(values.get(9)).unwrap_or_default()}),
            )
        })
        .collect();

    let mut disks: Vec<Value> = rows("DISK")
        .filter_map(|line| {
            let values: Vec<_> = line.split_whitespace().collect();
            let name = *values.get(2)?;
            if !disk_statistics_device(name) {
                return None;
            }
            let read_sectors = counter(values.get(5))?;
            let write_sectors = counter(values.get(9))?;
            let (read, write) = io("disk", name, (read_sectors, write_sectors), 512.0);
            let busy_ms = counter(values.get(12));
            let utilization = busy_ms.and_then(|busy_ms| {
                next.disk_busy_ms.insert(name.to_owned(), busy_ms);
                let before = *previous.disk_busy_ms.get(name)?;
                let delta = busy_ms.checked_sub(before)?;
                (elapsed > 0.0).then(|| (delta as f64 / (elapsed * 10.0)).min(100.0))
            });
            Some(
                json!({"name": name, "readBps": read.round(), "writeBps": write.round(),
                "readOps": counter(values.get(3)).unwrap_or_default(), "readSectors": read_sectors,
                "writeOps": counter(values.get(7)).unwrap_or_default(), "writeSectors": write_sectors,
                "ioTicks": busy_ms.unwrap_or_default(), "util": utilization}),
            )
        })
        .collect();

    let capacities = disk_capacities(rows("DF"));
    for disk in &mut disks {
        let capacity = disk["name"].as_str().and_then(|name| capacities.get(name));
        if let Some(capacity) = capacity {
            disk["capTotal"] = json!(capacity.total);
            disk["capUsed"] = json!(capacity.used);
            disk["capPercent"] = json!(percent(capacity.used, capacity.total));
            disk["mount"] = json!(capacity.mount);
        } else {
            disk["capTotal"] = Value::Null;
            disk["capUsed"] = Value::Null;
            disk["capPercent"] = Value::Null;
            disk["mount"] = Value::Null;
        }
    }

    let gpus: Vec<Value> = rows("GPU")
        .enumerate()
        .filter_map(|(index, row)| {
            let fields: Vec<_> = row.split(',').map(str::trim).collect();
            let [uuid, name, util, used, total, temp] = fields.as_slice() else {
                return None;
            };
            let mut gpu = gpu_csv_reading(index, name, util, used, total, temp);
            gpu["holder"] = json!(holders.and_then(|holders| holders.get(*uuid)));
            Some(gpu)
        })
        .collect();

    let processes: Vec<Value> = rows("PROC").take(300).filter_map(|line| {
        let mut raw_command = line;
        let fields: Vec<_> = line.split_whitespace().take(12).collect();
        if fields.len() < 12 { return None; }
        for field in &fields {
            raw_command = &raw_command.trim_start()[field.len()..];
        }
        let raw_command = raw_command.trim();
        let (argv0, args) = raw_command.split_once(' ').unwrap_or((raw_command, ""));
        let name = if argv0.starts_with('[') && argv0.ends_with(']') {
            argv0
        } else {
            argv0.rsplit('/').next().unwrap_or(argv0)
        };
        let command = if args.is_empty() { name.to_owned() } else { format!("{name} {args}") };
        let pid = fields[0].parse::<u32>().ok()?;
        let rss = number(fields[5]).map(|kb| kb * 1024.0);
        Some(json!({"pid": pid, "ppid": number(fields[1]), "user": fields[2],
            "cpuPercent": number(fields[3]), "memPercent": number(fields[4]), "memBytes": rss, "rss": rss,
            "state": fields[6].chars().next(), "priority": number(fields[7]), "nice": number(fields[8]),
            "vsz": number(fields[9]).map(|kb| kb * 1024.0), "elapsedSecs": number(fields[10]),
            "threads": number(fields[11]), "name": name, "command": command, "args": args}))
    }).collect();
    let uptime = rows("UPTIME")
        .flat_map(str::split_whitespace)
        .next()
        .and_then(number)?;
    let load: Vec<_> = rows("LOAD")
        .flat_map(str::split_whitespace)
        .take(3)
        .map(number)
        .collect();
    let mut cpu_info = rows("CPU").map(str::trim);
    let cpu_model = cpu_info
        .next()
        .filter(|model| !model.is_empty())
        .unwrap_or("Unknown CPU");
    let physical_cores = cpu_info
        .next()
        .and_then(|cores| cores.parse::<u32>().ok())
        .unwrap_or_default();
    let frequency = rows("CPU_KHZ")
        .filter_map(number)
        .map(|khz| khz / 1000.0)
        .chain(rows("CPU_MHZ").filter_map(number))
        .find(|mhz| *mhz > 0.0);
    let temperature = rows("CPU_TEMP")
        .filter_map(number)
        .map(|millidegrees| millidegrees / 1000.0)
        .filter(|celsius| (-40.0..=150.0).contains(celsius))
        .reduce(f64::max);
    let mut counts = rows("PROCCOUNT").filter_map(|field| field.parse::<usize>().ok());
    let total_procs = counts.next().unwrap_or_default().saturating_sub(1);
    let running = counts.next().unwrap_or_default();
    let mut hostinfo = rows("HOSTINFO");
    let os = hostinfo
        .next()
        .map(|value| value.trim_matches('"'))
        .filter(|value| !value.is_empty());
    let kernel = hostinfo.next();
    let arch = hostinfo.next();
    let ip = hostinfo
        .next()
        .and_then(|addresses| addresses.split_whitespace().next());
    let payload = json!({
        "host": host, "ok": true, "ts": ts, "error": null,
        "hostinfo": {"os": os, "kernel": kernel, "arch": arch, "ip": ip},
        "system": {"hostname": host, "uptime": uptime, "loadAvg": load},
        "cpu": {"model": cpu_model, "physicalCores": physical_cores, "logicalCores": cores.len(),
            "usage": aggregate?, "perCore": cores, "freq": frequency, "temp": temperature},
        "memory": {"total": total, "used": used, "free": free, "buffers": buffers,
            "cached": cached, "available": available, "percent": percent(used, total)},
        "swap": {"total": swap_total, "used": swap_used, "free": swap_free, "percent": percent(swap_used, swap_total)},
        "disks": disks, "network": network, "gpus": gpus, "processes": processes,
        "procStats": {"total": total_procs, "running": running}
    });
    *previous = next;
    Some(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_df_rolls_partitions_into_base_devices() {
        // The df fixture from the Electron collector test, plus a non-device mount.
        let capacities = disk_capacities(
            [
                "/dev/nvme0n1p1 1063256064 6291456 1056964608 1% /boot/efi",
                "/dev/nvme0n1p2 981757726720 442127187968 489632538624 48% /",
                "/dev/md0 15998932992000 6710886400000 9288046592000 42% /srv/raid",
                "/dev/mmcblk0p2 62277025792 22548578304 39728447488 37% /",
                "/dev/mapper/vg0-data 2147483648000 1073741824000 1073741824000 50% /data",
                "/dev/sda1 not-a-number 5 5 5% /junk",
                "overlay 800 400 0 50% /",
            ]
            .into_iter(),
        );
        assert_eq!(capacities.len(), 4);
        assert_eq!(capacities["nvme0n1"].total, 1_063_256_064 + 981_757_726_720);
        assert_eq!(capacities["nvme0n1"].used, 6_291_456 + 442_127_187_968);
        assert_eq!(capacities["nvme0n1"].mount, "/");
        assert_eq!(capacities["mmcblk0"].mount, "/");
        assert_eq!(capacities["md0"].mount, "/srv/raid");
        assert_eq!(capacities["mapper/vg0-data"].mount, "/data");
    }

    #[test]
    fn cpu_sensors_and_disk_busy_time_use_their_own_units() {
        let base = "===STAT===\ncpu 100 10 20 800\n===UPTIME===\n10.0 1.0\n";
        let frame = format!(
            "{base}===CPU===\n \n12\n===CPU_KHZ===\n3199900\n===CPU_MHZ===\n3300\n===CPU_TEMP===\n31000\n47500\nNaN\n200000\n===DISK===\n8 0 sda 33 0 100 0 49 0 200 0 0 300\n===NET===\neth0: 1200 54 0 0 0 0 0 0 2400 76 0 0 0 0 0 0"
        );
        let mut counters = Counters::default();
        let payload = parse("Test", 0, &frame, &mut counters, None).unwrap();
        assert_eq!(payload["cpu"]["model"], "Unknown CPU");
        assert_eq!(payload["cpu"]["physicalCores"], 12);
        assert_eq!(payload["cpu"]["freq"], 3199.9);
        assert_eq!(payload["cpu"]["temp"], 47.5);
        assert_eq!(payload["network"][0]["rxPkts"], 54);
        assert_eq!(payload["network"][0]["txPkts"], 76);
        assert_eq!(payload["disks"][0]["readOps"], 33);
        assert_eq!(payload["disks"][0]["readSectors"], 100);
        assert_eq!(payload["disks"][0]["writeOps"], 49);
        assert_eq!(payload["disks"][0]["writeSectors"], 200);
        assert_eq!(payload["disks"][0]["ioTicks"], 300);
        assert!(payload["disks"][0]["util"].is_null());

        let next = frame
            .replace("3199900", "0")
            .replace("0 0 300", "0 0 40000");
        let payload = parse("Test", 1000, &next, &mut counters, None).unwrap();
        assert_eq!(payload["cpu"]["freq"], 3300.0);
        assert_eq!(payload["disks"][0]["util"], 100.0);

        let payload = parse("Test", 2000, &frame, &mut counters, None).unwrap();
        assert!(payload["disks"][0]["util"].is_null());
        let payload = parse("Test", 3000, base, &mut counters, None).unwrap();
        assert_eq!(payload["cpu"]["physicalCores"], 0);
        assert!(payload["cpu"]["freq"].is_null());
        assert!(payload["cpu"]["temp"].is_null());
    }

    #[test]
    fn browser_payload_preserves_units_and_largest_vram_holder() {
        let frame = "\
===STAT===
cpu  100 10 20 800 5 1 2 2 10 1
cpu0 100 10 20 800 5 1 2 2 10 1
===MEM===
MemTotal: 8192 kB
MemAvailable: 2048 kB
===UPTIME===
10.0 1.0
===GPU===
GPU-a, NVIDIA Example, 20, 512, 1024, 30
GPU-b, NVIDIA Example 2, [N/A], 16, 1024, 31
===PROC===
1 0 user 1.0 2.0 64 S 20 0 256 42 1 program
";
        let holders = parse_gpu_holders(
            "GPU-a, 5, 256, /bin/tied\nGPU-a, 1, 256, /bin/program\nGPU-a, 2, 128, /bin/other\nGPU-b, 3, 8, /bin/third",
        );
        let mut counters = Counters::default();
        let payload = parse("Test", 0, frame, &mut counters, Some(&holders)).unwrap();
        assert_eq!(payload["memory"]["used"], 6144);
        assert_eq!(payload["gpus"][0]["memUsed"], 536870912.0);
        assert_eq!(payload["gpus"][0]["holder"]["program"], "program");
        assert_eq!(payload["gpus"][1]["holder"]["pid"], 3);
        assert!(payload["gpus"][1]["util"].is_null());
        assert_eq!(payload["processes"][0]["rss"], 65536.0);
        assert_eq!(payload["processes"][0]["args"], "");

        let next = frame.replace("100 10 20 800 5 1 2 2 10 1", "120 10 20 880 5 1 2 2 20 1");
        let payload = parse("Test", 1000, &next, &mut counters, None).unwrap();
        assert_eq!(payload["cpu"]["usage"], 27.3);
        assert!(payload["gpus"][0]["holder"].is_null());
    }
}
