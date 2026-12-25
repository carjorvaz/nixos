{
  lib,
  makeWrapper,
  mpv-unwrapped,
  pulseaudio,
  python3,
  runCommand,
  wlr-randr,
}:

runCommand "ott-kiosk"
  {
    nativeBuildInputs = [ makeWrapper ];
    meta = {
      description = "Lean 10-foot mpv TV kiosk controller for ott-rs";
      mainProgram = "ott-kiosk";
      platforms = lib.platforms.linux;
    };
  }
  ''
    mkdir -p "$out/bin" "$out/share/ott-kiosk"
    cp ${./ott_kiosk.py} "$out/share/ott-kiosk/ott_kiosk.py"
    cp ${./input.conf} "$out/share/ott-kiosk/input.conf"

    makeWrapper ${python3}/bin/python3 "$out/bin/ott-kiosk" \
      --add-flags "$out/share/ott-kiosk/ott_kiosk.py" \
      --set OTT_INPUT_CONF "$out/share/ott-kiosk/input.conf" \
      --prefix PATH : ${
        lib.makeBinPath [
          mpv-unwrapped
          pulseaudio
          wlr-randr
        ]
      }
  ''
