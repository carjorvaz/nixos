{ lib, ... }:

{
  options.graphical.defaultTerminal = lib.mkOption {
    type = lib.types.enum [
      "alacritty"
      "foot"
      "ghostty"
      "kitty"
      "wezterm"
    ];
    default = "foot";
    description = "Default terminal emulator for graphical environments.";
  };
}
