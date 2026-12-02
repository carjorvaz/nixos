# air: system DNS

Encrypted system DNS on `air` is handled by **Tailscale Global Nameservers**
pointing at **Quad9 Public DNS** with **Override DNS servers** enabled.

Tailscale's local `100.100.100.100` resolver automatically upgrades Quad9's IPs
(`9.9.9.9`, `149.112.112.112`, `2620:fe::fe`, `2620:fe::9`) to **DNS-over-HTTPS**
(`https://dns.quad9.net/dns-query`, TCP/443) while owning MagicDNS
(`tail01b8d.ts.net`) and single-label short names (`pius`, `trajanus`,
`hadrianus`) in one place. Both macOS `mDNSResponder` (all browsers, SSH,
`darwin-file-backup`, `nix-daemon`) and `/etc/resolv.conf` consumers (`dig`,
pure-Go binaries) use the same encrypted path.

## Setup (one-time, Tailscale Admin Console)

In **Tailscale Admin Console → DNS**:

1. Under **Global nameservers**, add **Quad9 Public DNS**:
   `9.9.9.9`, `149.112.112.112`, `2620:fe::fe`, `2620:fe::9`.
2. Toggle **Override DNS servers** to **ON**.
3. Keep **MagicDNS** enabled (`tail01b8d.ts.net`).
4. On `air`, keep **Use Tailscale DNS** enabled (`tailscale set --accept-dns=true`).

### Fleet coexistence

- **NixOS hosts (`trajanus`, `pius`, `hadrianus`, `tiberius`, `julius`):** all
  import `profiles/nixos/dns/blocky-doq.nix`, which sets `--accept-dns=false`.
  They ignore Tailscale Global Nameservers and remain on local Blocky DoQ.
- **TV (`bravia-3`):** keeps Android Private DNS (`dns.adguard-dns.com`) with
  Tailscale DNS disabled (`tun1` carries no DNS servers). Self-hosted services
  (`jellyfin.vaz.ovh`, `ott-web.vaz.ovh`) use public DNS names and keep working.
- **iPhone (`iphone-13`):** Tailscale stays off by default (uses its local
  AdGuard public DNS profile) and inherits encrypted Quad9 DoH when Tailscale is
  toggled on.

## Verify

```sh
just mac-dns-check
```

Verifies:

- `tailscale dns status` has Tailscale DNS enabled with Quad9 resolvers.
- `scutil --dns` routes through `100.100.100.100` with `tail01b8d.ts.net`.
- Both `pius.tail01b8d.ts.net` and single-label `pius` resolve to
  `100.121.87.116` via `dscacheutil` (needed by `/etc/nix/machines`, SSH, and
  `darwin-file-backup`).
- Both `/etc/resolv.conf` (`dig`) and macOS `mDNSResponder` (`dns-sd`) reach
  Quad9 over DoH (`proto.on.quad9.net TXT` returns `"doh"`, Lisbon PoP ~6–7 ms).

## Captive portals

Tailscale detects captive portals natively. If a hotel/airport login page still
does not load:

```sh
just mac-dns-off
```

(Or uncheck **Use Tailscale DNS** / pause Tailscale from the menu bar.) Sign in
through the portal, then re-enable:

```sh
just mac-dns-on
```

Both commands work offline without `sudo` and require no profile reinstall.

## Why this design

- **Not AdGuard on Tailscale:** `Tailscale.app`'s built-in DoH upgrade table
  does not include AdGuard (`94.140.14.14` / `2a10:50c0::ad1:ff`), so adding
  AdGuard to Tailscale Global Nameservers sends plaintext UDP/53 at ~40–50 ms
  instead of Quad9's ~6–7 ms DoH. Browsers on `air` already block ads via uBlock
  Origin / Brave Shields without DNS-level false positives.
- **Not a macOS `.mobileconfig` DoH profile:** Tailscale's Network Extension
  still registers `SupplementalMatchDomains = [""]` (`utun4`) and owns
  `/etc/resolv.conf` even with Override DNS off, causing `/etc/resolv.conf`
  queries to bypass the profile in plaintext and requiring manual System
  Settings re-approval after every captive-portal removal.
- **Not local Blocky on macOS (for now):** Blocky DoQ is viable if
  Tailscale-independent encryption is ever required (`nixpkgs-darwin` ships
  Blocky 0.35+), at the cost of a root `launchd` daemon and a static
  `networking.knownNetworkServices` interface list.
- **Router note:** On the apartment DIGI ZTE F8748, IPv4 DHCP and DHCPv6 are set
  to AdGuard Public DNS (`94.140.14.14`/`15.15`, `2a10:50c0::ad1:ff`/`ad2:ff`),
  but the router's `Serviço RA` still hardcodes ISP IPv6 DNS in RA RDNSS — so
  client-side encrypted DNS remains authoritative.
