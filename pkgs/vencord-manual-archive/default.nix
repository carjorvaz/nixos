{ vencord }:

vencord.overrideAttrs (old: {
  pname = "vencord-manual-archive";

  # The pinned nixpkgs-darwin ships Vencord 1.15.7, which predates the rspack
  # compatibility fixes made upstream on 2026-10-30 (commits ba8453ebac
  # "WebpackPatcher: Fix error with new rspack" and a764679e9f "WebpackAPI:
  # Fix finds not working with new rspack"). Discord's current web bundle is
  # built with rspack, whose `n.d(exports, getters, values)` helper takes
  # three arguments and whose module objects have no `id`/`loaded` fields.
  # Without the backport, the patcher replaces `d` with a two-argument
  # version, so rspack value exports are never defined and the Discord
  # renderer never mounts (blank window). Drop this patch once the pin is
  # bumped past Vencord 1.15.16.
  patches = (old.patches or [ ]) ++ [ ./rspack-compat.patch ];

  postPatch = (old.postPatch or "") + ''
    mkdir -p src/userplugins/manualChannelArchive
    cp ${./plugin/archive.ts} src/userplugins/manualChannelArchive/archive.ts
    cp ${./plugin/index.tsx} src/userplugins/manualChannelArchive/index.tsx
    cp ${./plugin/native.ts} src/userplugins/manualChannelArchive/native.ts
    cp ${./plugin/state.ts} src/userplugins/manualChannelArchive/state.ts
  '';

  meta = old.meta // {
    description = "Vencord with the explicit manual channel text archive plugin";
  };
})
