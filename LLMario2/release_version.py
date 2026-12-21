"""Shared version for LLMario2 packages and the native Studio window."""
VERSION = "2.3.0-beta.1"
BUILD = 4
SHORT_VERSION, _, BETA = VERSION.partition("-beta.")
LABEL = SHORT_VERSION + (f" Beta {BETA}" if BETA else "")
APP_NAME = f"LLMario2 {LABEL}"
PACKAGE = f"LLMario2-{VERSION}"

if __name__ == "__main__":
    print(APP_NAME)
    print(SHORT_VERSION)
    print(BUILD)
    print(PACKAGE)
