import { bindAsrEvents } from "./asr.js";
import { bindComposerEvents } from "./composer.js";
import { bindConfirmationDialogsEvents } from "./confirmation-dialogs.js";
import { bindGlobalEvents } from "./global.js";
import { bindKnowledgeEvents } from "./knowledge.js";
import { bindModelLibraryEvents } from "./model-library.js";
import { bindNavigationEvents } from "./navigation.js";
import { bindOcrEvents } from "./ocr.js";
import { bindPreferencesEvents } from "./preferences.js";
import { bindSettingsDialogsEvents } from "./settings-dialogs.js";
import { bindTtsEvents } from "./tts.js";

function bindEvents() {
  bindKnowledgeEvents();
  bindNavigationEvents();
  bindComposerEvents();
  bindSettingsDialogsEvents();
  bindConfirmationDialogsEvents();
  bindPreferencesEvents();
  bindAsrEvents();
  bindTtsEvents();
  bindOcrEvents();
  bindModelLibraryEvents();
  bindGlobalEvents();
}

export { bindEvents };
