import Foundation
import CoreWLAN

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("usage: wifi_helper join <ssid> <pass_file> | disassociate | status\n", stderr)
    exit(2)
}
guard let iface = CWWiFiClient.shared().interface() else {
    fputs("ERR: no Wi-Fi interface\n", stderr)
    exit(1)
}
let cmd = args[1]
if cmd == "status" {
    print("rssi:", iface.rssiValue(), "ch:", iface.wlanChannel()?.channelNumber ?? 0, "power:", iface.powerOn())
} else if cmd == "disassociate" {
    iface.disassociate()
    print("DISASSOCIATED")
} else if cmd == "join" {
    guard args.count >= 4 else { exit(2) }
    let ssid = args[2]
    let passPath = args[3]
    let pass = try String(contentsOfFile: passPath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
    var best: CWNetwork? = nil
    for attempt in 1...12 {
        if let nets = try? iface.scanForNetworks(withName: ssid), !nets.isEmpty {
            best = nets.max(by: { $0.rssiValue < $1.rssiValue })
            break
        }
        fputs("scan attempt \(attempt)/12 empty, retrying...\n", stderr)
        Thread.sleep(forTimeInterval: 1.5)
    }
    guard let target = best else {
        fputs("ERR: SSID \(ssid) not found in 12 scans\n", stderr)
        exit(3)
    }
    print("FOUND ssid=\(target.ssid ?? ssid) rssi=\(target.rssiValue) ch=\(target.wlanChannel?.channelNumber ?? 0)")
    fflush(stdout)
    try iface.associate(to: target, password: pass)
    print("JOIN_OK rssi=\(iface.rssiValue()) ch=\(iface.wlanChannel()?.channelNumber ?? 0)")
} else {
    fputs("unknown cmd\n", stderr)
    exit(2)
}
