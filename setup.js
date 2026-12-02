// =========================================================
// BalanceStep setup survey
// Saves the answers in this browser only (localStorage).
// =========================================================

// The name the profile is saved under in the browser
const STORAGE_KEY = "balancestep-profile";

// Grab the parts of the page we need
const form = document.getElementById("setup-form");
const message = document.getElementById("form-message");
const clearButton = document.getElementById("clear-button");
const savedSection = document.getElementById("saved-profile");
const summary = document.getElementById("profile-summary");

// Friendly labels for the summary box
const LABELS = {
  nickname: "Nickname or code",
  footType: "Foot type",
  shoeStyle: "Shoe style",
  shoeSize: "Shoe size",
  footLength: "Foot length",
  footWidth: "Foot width",
  bodyWeight: "Body weight",
  dominantFoot: "Dominant foot",
  condition: "Diagnosed condition",
  savedAt: "Saved on",
};

// ---------- Reading and writing the saved profile ----------

function loadProfile() {
  // try/catch: some private-browsing modes block storage
  try {
    const text = localStorage.getItem(STORAGE_KEY);
    return text ? JSON.parse(text) : null;
  } catch (error) {
    return null;
  }
}

function saveProfile(profile) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(profile));
    return true;
  } catch (error) {
    return false;
  }
}

// ---------- Turning the form into data and back ----------

function readForm() {
  const data = new FormData(form);
  const size = data.get("shoeSize");
  return {
    nickname: (data.get("nickname") || "").trim(),
    footType: data.get("footType") || "",
    shoeStyle: data.get("shoeStyle") || "",
    shoeSize: size ? `${size} (${data.get("sizeSystem")})` : "",
    shoeSizeNumber: size || "",
    sizeSystem: data.get("sizeSystem"),
    footLengthCm: data.get("footLength") || "",
    footWidthCm: data.get("footWidth") || "",
    bodyWeightKg: data.get("bodyWeight") || "",
    footLength: data.get("footLength") ? `${data.get("footLength")} cm` : "",
    footWidth: data.get("footWidth") ? `${data.get("footWidth")} cm` : "",
    bodyWeight: data.get("bodyWeight") ? `${data.get("bodyWeight")} kg` : "",
    dominantFoot: data.get("dominantFoot") || "",
    condition: data.get("condition") || "",
    consent: data.get("consent") === "yes",
    savedAt: new Date().toLocaleString(),
  };
}

function fillForm(profile) {
  form.nickname.value = profile.nickname || "";
  form.shoeSize.value = profile.shoeSizeNumber || "";
  form.footLength.value = profile.footLengthCm || "";
  form.footWidth.value = profile.footWidthCm || "";
  form.bodyWeight.value = profile.bodyWeightKg || "";
  if (profile.sizeSystem) form.sizeSystem.value = profile.sizeSystem;
  // Tick the saved radio buttons
  ["footType", "shoeStyle", "dominantFoot", "condition"].forEach((name) => {
    const box = form.querySelector(`input[name="${name}"][value="${profile[name]}"]`);
    if (box) box.checked = true;
  });
  form.consent.checked = Boolean(profile.consent);
}

// ---------- Showing the saved profile ----------

function showSummary(profile) {
  summary.innerHTML = "";
  if (!profile) {
    savedSection.hidden = true;
    return;
  }
  Object.keys(LABELS).forEach((key) => {
    const term = document.createElement("dt");
    term.textContent = LABELS[key];
    const value = document.createElement("dd");
    value.textContent = profile[key] || "Not answered";
    summary.append(term, value);
  });
  savedSection.hidden = false;
}

function showMessage(text, isError) {
  message.textContent = text;
  message.classList.toggle("is-error", Boolean(isError));
}

// ---------- Buttons ----------

form.addEventListener("submit", (event) => {
  event.preventDefault(); // stop the page from reloading

  const profile = readForm();

  // The three most useful answers for grouping tests
  if (!profile.footType || !profile.shoeStyle || !profile.dominantFoot) {
    showMessage("Please choose a foot type, shoe style and dominant foot before saving.", true);
    return;
  }

  // Nobody's information is saved without consent
  if (!profile.consent) {
    showMessage("Please tick the consent box. Only save a profile for yourself or someone with a signed consent form.", true);
    return;
  }

  if (saveProfile(profile)) {
    showSummary(profile);
    showMessage("Profile saved on this device.");
  } else {
    showMessage("This browser blocked saving (private browsing?). Try a normal window.", true);
  }
});

clearButton.addEventListener("click", () => {
  try { localStorage.removeItem(STORAGE_KEY); } catch (error) { /* ignore */ }
  form.reset();
  showSummary(null);
  showMessage("Answers cleared.");
});

// ---------- When the page first opens ----------

const existing = loadProfile();
if (existing) {
  fillForm(existing);
  showSummary(existing);
}
