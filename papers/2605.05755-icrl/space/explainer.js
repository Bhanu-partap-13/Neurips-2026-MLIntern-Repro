const WF = {
  sarsa: {
    mdp0_commit_diff: 0.0,
    constructed_median_step_error: 2.9373012322322594e-07,
    constructed_max_step_error: 1.0475988496219235e-06,
    learned_median_step_error: 0.002170731742205615,
    learned_100prompt_median_error: 0.0021698916559060605,
    learned_residual_P12: 0.0012789003797009893,
    learned_residual_V21: 0.0020189061798260603,
    eps_sweep: {
      "0.0": { median_step_error: 3.205509531522168e-07, expected_abs_cos: 1.0 },
      "1e-06": { median_step_error: 2.6691328642127804e-06, expected_abs_cos: 0.9999999999995 },
      "0.0001": { median_step_error: 0.00026384548594050763, expected_abs_cos: 0.999999995 },
      "0.001": { median_step_error: 0.0026401479525026356, expected_abs_cos: 0.999999500000375 },
      "0.01": { median_step_error: 0.026388122628722355, expected_abs_cos: 0.9999500037496877 },
      "0.1": { median_step_error: 0.2634616463984003, expected_abs_cos: 0.9950371902099893 },
      "0.3": { median_step_error: 0.7991691210158154, expected_abs_cos: 0.9578262852211513 },
      "1.0": { median_step_error: 3.060403257575982, expected_abs_cos: 0.7071067811865475 }
    }
  },
  ac: {
    mdp0_commit_diff: 0.0,
    constructed_median_step_error: 2.314967708078689e-07,
    constructed_max_step_error: 2.4603203771010427e-06,
    learned_median_step_error: 0.002831926494519904,
    learned_100prompt_median_error: 0.0017319683859999139,
    learned_residual_P12: 0.002035472794027071,
    learned_residual_V21: 0.0016568203593578161,
    eps_sweep: {
      "0.0": { median_step_error: 2.0181601494245035e-07, expected_abs_cos: 1.0 },
      "1e-06": { median_step_error: 1.6894479484832977e-06, expected_abs_cos: 0.9999999999995 },
      "0.0001": { median_step_error: 0.00016147421137437508, expected_abs_cos: 0.999999995 },
      "0.001": { median_step_error: 0.001614574994893335, expected_abs_cos: 0.999999500000375 },
      "0.01": { median_step_error: 0.0161427019989057, expected_abs_cos: 0.9999500037496877 },
      "0.1": { median_step_error: 0.16096564291861493, expected_abs_cos: 0.9950371902099893 },
      "0.3": { median_step_error: 0.4924386911225651, expected_abs_cos: 0.9578262852211513 },
      "1.0": { median_step_error: 1.8359042988475713, expected_abs_cos: 0.7071067811865475 }
    }
  }
};

let currentAlgo = "sarsa";
let currentEps = "0.0";

function render() {
  const d = WF[currentAlgo];
  const row = d.eps_sweep[currentEps];
  const elErr = document.getElementById("exp-err");
  const elCos = document.getElementById("exp-cos");
  const elLearned = document.getElementById("exp-learned");
  const elNote = document.getElementById("exp-note");
  const elMeter = document.getElementById("exp-meter");
  const elPrint = document.getElementById("exp-printed");
  if (!elErr || !elCos || !elLearned || !elNote) return;

  elErr.textContent = row.median_step_error.toExponential(2);
  elCos.textContent = row.expected_abs_cos.toFixed(6);
  elLearned.textContent = d.learned_100prompt_median_error.toExponential(2);
  if (elPrint) {
    elPrint.textContent = `Table 1 prints: ${row.expected_abs_cos.toFixed(3)}`;
  }

  const epsVal = parseFloat(currentEps);
  let verdictNote = "The rounded similarity is 1.000. The update still has a measurable difference.";
  let stateClass = "status-pill";
  let meterColor = "var(--green)";

  if (epsVal > 0.14) {
    verdictNote = "This large change is no longer a close weight match. It is an illustration, not a trained run.";
    stateClass = "status-pill fail";
    meterColor = "var(--red)";
  } else if (epsVal > 0.032) {
    verdictNote = "The similarity now prints below 1.000, and the update has moved farther away.";
    stateClass = "status-pill warn";
    meterColor = "var(--amber)";
  } else if (epsVal >= 0.001) {
    verdictNote = "It still prints as 1.000, even though the update difference has grown.";
  }

  elNote.textContent = `${currentAlgo.toUpperCase()} @ ε = ${currentEps}: ${verdictNote}`;
  elNote.className = stateClass;

  if (elMeter) {
    const pct = Math.max(4, Math.min(100, row.expected_abs_cos * 100));
    elMeter.style.width = `${pct.toFixed(2)}%`;
    elMeter.style.backgroundColor = meterColor;
  }
}

function wireGroup(selector, onSelect) {
  const buttons = Array.from(document.querySelectorAll(selector));
  buttons.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      onSelect(btn);
      buttons.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      render();
    });
    btn.addEventListener("keydown", (e) => {
      let next = -1;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % buttons.length;
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx - 1 + buttons.length) % buttons.length;
      if (next >= 0) {
        e.preventDefault();
        buttons[next].focus();
        buttons[next].click();
      }
    });
  });
}

wireGroup("[data-algo]", (btn) => { currentAlgo = btn.dataset.algo; });
const epsilonSelect = document.getElementById("epsilon-select");
if (epsilonSelect) {
  epsilonSelect.addEventListener("change", () => {
    currentEps = epsilonSelect.value;
    render();
  });
}
render();
