# air: system DNS

Quad9 DNS-over-HTTPS, applied with a macOS configuration profile. The goal is
encrypted DNS for everything that uses the system resolver, while Tailscale's
MagicDNS keeps owning `tail01b8d.ts.net`.

## Install

```sh
just mac-dns-install
```

That opens `quad9-doh.mobileconfig`. macOS no longer lets the `profiles` CLI
install profiles (since 11.0), so the rest is manual and one-time:

1. System Settings → General → Device Management → **+** (or double-click the
   file) and pick `quad9-doh.mobileconfig`.
2. Approve the "Not Signed" warning; unsigned is expected for a locally built
   profile.
3. Authenticate with an admin password / Touch ID (the profile is
   `PayloadScope: System`, which macOS 26.2+ requires for DNS profiles;
   without it the installer fails with a "VPN service" error).

## Verify

```sh
just mac-dns-check
```

It checks the resolver set, that `pius.tail01b8d.ts.net` still resolves to
`100.121.87.116`, that public names resolve, and that an HTTPS/2 connection to
Quad9:443 exists. Exit code is non-zero if anything is wrong.

`dig`, `host` and `nslookup` are deliberately **not** used for verification:
they read `/etc/resolv.conf` (Tailscale's `100.100.100.100`) and bypass the
system resolver, so they look "wrong" even when the profile is working.

## Remove

```sh
just mac-dns-off
```

Falls back to the DHCP resolvers (currently Digi's IPv6 servers, with AdGuard
as the fallback pair). No internet access is needed to remove the profile.
Reinstall with `just mac-dns-install` and the same two clicks.

## Captive portals

This is the known cost of encrypted DNS. A captive portal works by hijacking
DNS; a system-wide DoH resolver ignores the hijack, so the portal's DNS answers
never arrive and the login sheet can come up blank. Apple sometimes exempts the
Captive Network Assistant, but it is not reliable across macOS versions and
portal types ([Apple forums](https://developer.apple.com/forums/thread/704833),
[Dnsium](https://www.dnsium.com/blog/captive-portal-encrypted-dns-login-page-fix)).

If a portal will not load:

1. Toggle Wi-Fi off/on and rejoin; wait for the sign-in sheet.
2. Still stuck: `just mac-dns-off` (works offline), sign in, then
   `just mac-dns-install` and re-approve the profile.

Removal is one command and needs no network, so keep the profile installed only
while it is not in the way. If portal Wi-Fi becomes a frequent problem, the
alternative is the local-resolver design (Blocky on `127.0.0.1`, Wi-Fi DNS set
to loopback): then `networksetup -setdnsservers Wi-Fi Empty` toggles back to
DHCP DNS without reinstalling anything, at the cost of a root daemon.

## Notes

- Only apps that use the system resolver are covered. A browser with its own
  DoH (Firefox TRR, Chrome secure DNS) or a network extension (VPN, WARP) can
  bypass the profile.
- Tailscale's "Override local DNS" must stay **off**. If it is enabled,
  `100.100.100.100` becomes the primary resolver and shadows this profile.
- The profile is not managed by nix-darwin; it survives reboots and macOS
  updates, and has to be reinstalled manually after a macOS reinstall.
- Quad9 endpoint: `https://dns.quad9.net/dns-query`, addresses
  `9.9.9.9`, `149.112.112.112`, `2620:fe::fe`, `2620:fe::9`. Measured from this
  machine: ~7 ms RTT, ~8.5 ms per DoH query.
