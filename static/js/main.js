/**
 * LoanSense AI — Modern Fintech Client Engine (v3.0 Pro)
 * Controls: 3-way Theme Switcher, Quick Examples (2 Strong, 2 Weak),
 *           Loan Product Selector, Segmented Pills, Live Affordability HUD,
 *           Range Synchronization, Speedometer Gauge, and What-If Simulator.
 */

/* ============================================================
   1. DOM-READY INITIALIZATION
   ============================================================ */
document.addEventListener('DOMContentLoaded', function () {
  initSecurityAndActionHandlers();
  initThemeSwitcher();
  initLoanProductSelector();
  initSegmentedControls();
  initQuickDemoProfiles();
  initCurrencyFormattersAndChips();
  initTermSliderSync();
  initExistingLoansToggle();
  initLiveAffordabilityHUD();
  initFormProgressTracker();
  initFormReset();
  initSubmitButtonLoading();
  initNavbarScrollEffect();
  initSpeedometerGauge();
  initWhatIfSimulator();
  initConfettiCelebration();
});

function initSecurityAndActionHandlers() {
  document.querySelectorAll('[data-action="dismiss-flash"]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      const msg = btn.closest('.flash-message');
      if (msg) msg.remove();
    });
  });

  document.querySelectorAll('[data-action="print"]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      window.print();
    });
  });
}

/* ============================================================
   2. 3-WAY THEME SWITCHER (Dark / Auto / Light)
   ============================================================ */
function initThemeSwitcher() {
  const STORAGE_KEY = 'loansense-theme';
  const ORDER = ['dark', 'system', 'light'];
  const html = document.documentElement;
  const slider = document.getElementById('theme-slider');
  const buttons = {
    dark:   document.getElementById('theme-btn-dark'),
    system: document.getElementById('theme-btn-system'),
    light:  document.getElementById('theme-btn-light'),
  };

  if (!slider || !buttons.dark) return;

  function resolveTheme(pref) {
    if (pref === 'system') {
      return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
    }
    return pref;
  }

  function moveSlider(pref) {
    const idx = ORDER.indexOf(pref);
    slider.style.transform = 'translateX(calc(' + (idx === -1 ? 0 : idx) + ' * 100%))';
  }

  function updateAriaPressed(activePref) {
    ORDER.forEach(function (p) {
      const btn = buttons[p];
      if (btn) btn.setAttribute('aria-pressed', p === activePref ? 'true' : 'false');
    });
  }

  function applyTheme(pref) {
    const theme = resolveTheme(pref);
    html.setAttribute('data-theme', theme);
    html.setAttribute('data-theme-pref', pref);
    localStorage.setItem(STORAGE_KEY, pref);
    moveSlider(pref);
    updateAriaPressed(pref);
  }

  const saved = localStorage.getItem(STORAGE_KEY) || 'system';
  requestAnimationFrame(function () {
    moveSlider(saved);
    updateAriaPressed(saved);
  });

  ORDER.forEach(function (pref) {
    const btn = buttons[pref];
    if (btn) {
      btn.addEventListener('click', function () {
        applyTheme(pref);
      });
    }
  });

  const mq = window.matchMedia('(prefers-color-scheme: light)');
  const onSystemChange = function () {
    if ((localStorage.getItem(STORAGE_KEY) || 'system') === 'system') {
      html.setAttribute('data-theme', mq.matches ? 'light' : 'dark');
    }
  };
  if (mq.addEventListener) {
    mq.addEventListener('change', onSystemChange);
  } else if (mq.addListener) {
    mq.addListener(onSystemChange);
  }
}

/* ============================================================
   3. QUICK EXAMPLES (2 Strong, 2 Weak)
   ============================================================ */
function initQuickDemoProfiles() {
  const form = document.getElementById('loan-form');
  if (!form || typeof DEMO_SCENARIOS === 'undefined') return;

  document.querySelectorAll('.demo-fill-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      const key = btn.getAttribute('data-demo');
      const scenario = DEMO_SCENARIOS[key];
      if (!scenario || !scenario.values) return;

      const entries = Object.entries(scenario.values);
      entries.forEach(function ([field, value], i) {
        setTimeout(function () {
          // 1. Handle Loan_Type card selection
          if (field === 'Loan_Type') {
            const card = document.querySelector(`.loan-type-card[data-loan-type="${value}"]`);
            if (card) card.click();
            return;
          }

          // 2. Handle Segmented Controls / Hidden fields
          const segContainer = document.querySelector(`[data-for="${field}"]`);
          if (segContainer) {
            const targetBtn = segContainer.querySelector(`[data-val="${value}"]`);
            if (targetBtn) targetBtn.click();
            return;
          }

          // 3. Regular Input / Select
          const el = form.elements[field];
          if (el) {
            el.value = value;
            el.classList.add('field-highlight');
            setTimeout(() => el.classList.remove('field-highlight'), 600);
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
          }
        }, i * 40);
      });

      // Visual feedback on clicked demo button
      btn.classList.add('demo-btn-active');
      setTimeout(() => btn.classList.remove('demo-btn-active'), 500);
    });
  });
}

/* ============================================================
   4. LOAN PRODUCT SELECTOR GRID
   ============================================================ */
function initLoanProductSelector() {
  const cards = document.querySelectorAll('.loan-type-card');
  const hiddenInput = document.getElementById('Loan_Type_input');
  if (!cards.length || !hiddenInput) return;

  // Check if user came from documentation page with a preselected loan type
  const preselect = localStorage.getItem('loansense_preselect_loan');
  if (preselect) {
    localStorage.removeItem('loansense_preselect_loan');
    const targetCard = document.querySelector(`.loan-type-card[data-loan-type="${preselect}"]`);
    if (targetCard) {
      setTimeout(() => targetCard.click(), 150);
    }
  }

  cards.forEach(function (card) {
    card.addEventListener('click', function (e) {
      // If user clicked the "Required Documents" mini-link inside the card, let the link open in new tab
      if (e.target.closest('.loan-doc-mini-link')) {
        return;
      }

      cards.forEach(c => {
        c.classList.remove('active');
        c.setAttribute('aria-checked', 'false');
      });
      card.classList.add('active');
      card.setAttribute('aria-checked', 'true');

      const loanType = card.getAttribute('data-loan-type');
      hiddenInput.value = loanType;

      // Dispatch change event to immediately register this field in the progress tracker (1 of 12 fields)
      hiddenInput.dispatchEvent(new Event('input', { bubbles: true }));
      hiddenInput.dispatchEvent(new Event('change', { bubbles: true }));

      // Re-trigger live affordability
      updateLiveAffordability();
    });

    card.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        card.click();
      }
    });
  });
}

/* ============================================================
   5. SEGMENTED CONTROL BUTTONS & PILLS
   ============================================================ */
function initSegmentedControls() {
  document.querySelectorAll('.segmented-control, .segmented-control-mini, .credit-toggle-grid').forEach(function (container) {
    const fieldName = container.getAttribute('data-for');
    const hiddenInput = document.getElementById(fieldName) || container.querySelector(`input[name="${fieldName}"]`);
    const buttons = container.querySelectorAll('.segment-pill, .segment-pill-mini, .credit-toggle-card');

    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        buttons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        const val = btn.getAttribute('data-val');
        if (hiddenInput) {
          hiddenInput.value = val;
          hiddenInput.dispatchEvent(new Event('change', { bubbles: true }));
          hiddenInput.dispatchEvent(new Event('input', { bubbles: true }));
        }

        // Handle existing loans toggle dynamically
        if (fieldName === 'Has_Existing_Loans') {
          handleExistingLoansToggleUI(val === 'Yes');
        }
      });
    });
  });
}

/* ============================================================
   6. EXISTING LOANS EXPANDABLE ACCORDION
   ============================================================ */
function initExistingLoansToggle() {
  const hiddenInput = document.getElementById('Has_Existing_Loans');
  if (hiddenInput) {
    handleExistingLoansToggleUI(hiddenInput.value === 'Yes');
  }
}

function handleExistingLoansToggleUI(showDetails) {
  const detailsEl = document.getElementById('existing-loan-details');
  const numLoansInput = document.getElementById('Num_Existing_Loans');
  const emiInput = document.getElementById('Existing_Monthly_EMI');

  if (!detailsEl) return;

  if (showDetails) {
    detailsEl.style.display = 'grid';
    if (numLoansInput) numLoansInput.required = true;
    if (emiInput) emiInput.required = true;
  } else {
    detailsEl.style.display = 'none';
    if (numLoansInput) { numLoansInput.required = false; numLoansInput.value = '0'; }
    if (emiInput) { emiInput.required = false; emiInput.value = '0'; }
  }
  updateLiveAffordability();
}

/* ============================================================
   7. CURRENCY FORMATTERS & QUICK CHIPS
   ============================================================ */
function initCurrencyFormattersAndChips() {
  const currencyFields = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Existing_Monthly_EMI'];

  currencyFields.forEach(function (id) {
    const input = document.getElementById(id);
    const display = document.getElementById(id + '-display');
    if (!input) return;

    function format() {
      const val = parseFloat(String(input.value || '').replace(/,/g, ''));
      if (isNaN(val) || val <= 0) {
        if (display) display.textContent = '';
        return;
      }
      if (display) {
        if (val >= 10000000) {
          display.textContent = `₹ ${(val / 10000000).toFixed(2)} Cr`;
        } else if (val >= 100000) {
          display.textContent = `₹ ${(val / 100000).toFixed(2)} L`;
        } else {
          display.textContent = `₹ ${Math.round(val).toLocaleString('en-IN')}`;
        }
      }
    }

    input.addEventListener('input', format);
    input.addEventListener('change', format);
    format();
  });

  // Quick Chip click handles
  document.querySelectorAll('.quick-chip').forEach(function (chip) {
    chip.addEventListener('click', function () {
      const targetId = chip.getAttribute('data-target');
      const addVal = parseFloat(chip.getAttribute('data-add') || '0');
      const setVal = chip.getAttribute('data-val');
      const input = document.getElementById(targetId);
      if (!input) return;

      if (setVal !== null && setVal !== undefined) {
        input.value = setVal;
      } else {
        const cur = parseFloat(String(input.value || '0').replace(/,/g, '')) || 0;
        input.value = cur + addVal;
      }

      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
  });
}

/* ============================================================
   8. TERM SLIDER & YEAR CONVERTER SYNC
   ============================================================ */
function initTermSliderSync() {
  const termInput = document.getElementById('Loan_Amount_Term');
  const termSlider = document.getElementById('Loan_Amount_Term_slider');
  const yearsDisplay = document.getElementById('term-years-display');

  if (!termInput || !termSlider) return;

  function update(val) {
    const m = parseInt(val) || 0;
    const y = (m / 12).toFixed(1).replace('.0', '');
    if (yearsDisplay) {
      yearsDisplay.textContent = m > 0 ? `${y} years` : '';
    }
  }

  termInput.addEventListener('input', function () {
    termSlider.value = termInput.value;
    update(termInput.value);
    updateLiveAffordability();
  });

  termSlider.addEventListener('input', function () {
    termInput.value = termSlider.value;
    update(termSlider.value);
    updateLiveAffordability();
    termInput.dispatchEvent(new Event('change', { bubbles: true }));
  });

  update(termInput.value || '');
}

/* ============================================================
   9. LIVE AFFORDABILITY HUD & DTI METER
   ============================================================ */
function initLiveAffordabilityHUD() {
  const watchFields = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Existing_Monthly_EMI'
  ];

  watchFields.forEach(function (id) {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('input', updateLiveAffordability);
      el.addEventListener('change', updateLiveAffordability);
    }
  });

  updateLiveAffordability();
}

function updateLiveAffordability() {
  const parse = id => parseFloat(String(document.getElementById(id)?.value || '').replace(/,/g, '')) || 0;
  const income = parse('ApplicantIncome');
  const coIncome = parse('CoapplicantIncome');
  const loanAmt = parse('LoanAmount');
  const term = parseFloat(document.getElementById('Loan_Amount_Term')?.value) || 0;
  const existingEMI = parse('Existing_Monthly_EMI');

  const totalIncome = income + coIncome;
  const newEMI = term > 0 ? loanAmt / term : 0;
  const totalDebt = newEMI + existingEMI;
  const netDisposable = totalIncome - totalDebt;
  const totalDTI = totalIncome > 0 ? (totalDebt / totalIncome) * 100 : 0;

  const card = document.getElementById('affordability-card');
  const pill = document.getElementById('affordability-pill');
  const netEl = document.getElementById('net-disposable');
  const dtiEl = document.getElementById('total-dti');
  const emiEl = document.getElementById('new-emi');
  const dtiFill = document.getElementById('dti-meter-fill');
  const statusEl = document.getElementById('afford-status');

  if (!card || !netEl) return;

  const fmt = v => '₹ ' + Math.round(v).toLocaleString('en-IN');

  if (totalIncome === 0 && loanAmt === 0) {
    netEl.textContent = '₹ —';
    dtiEl.textContent = '— %';
    emiEl.textContent = '₹ —';
    if (dtiFill) dtiFill.style.width = '0%';
    card.className = 'affordability-card';
    if (statusEl) { statusEl.className = 'afford-status'; statusEl.textContent = ''; }
    if (pill) { pill.textContent = 'Ready'; pill.className = 'affordability-badge-pill'; }
    return;
  }

  emiEl.textContent = loanAmt > 0 && term > 0 ? fmt(newEMI) : '₹ —';
  netEl.textContent = totalIncome > 0 ? fmt(netDisposable) : '₹ —';
  dtiEl.textContent = totalIncome > 0 ? totalDTI.toFixed(1) + ' %' : '— %';

  if (dtiFill) {
    const meterPct = Math.min(Math.max(totalDTI, 0), 100);
    dtiFill.style.width = meterPct + '%';
  }

  // Active Loan Type DTI Ceiling
  const activeLoanType = document.getElementById('Loan_Type_input')?.value;
  const cfg = (typeof LOAN_TYPE_CONFIG !== 'undefined' && activeLoanType && LOAN_TYPE_CONFIG[activeLoanType]) ? LOAN_TYPE_CONFIG[activeLoanType] : null;
  const maxAllowedDTI = cfg ? cfg.max_dti : 60;

  let level = 'good';
  let pillText = 'Healthy DTI (≤ 40%)';
  if (totalDTI > maxAllowedDTI || netDisposable < 0) {
    level = 'danger';
    pillText = `Critical DTI (> ${maxAllowedDTI}%)`;
  } else if (totalDTI > 40 || netDisposable < 2000) {
    level = 'warning';
    pillText = 'Elevated DTI (40–60%)';
  }

  card.className = `affordability-card ${level}`;
  netEl.className = `afford-value ${level}`;
  dtiEl.className = `afford-value ${level}`;
  emiEl.className = 'afford-value';

  if (pill) {
    pill.textContent = pillText;
    pill.className = `affordability-badge-pill ${level}`;
  }

  if (statusEl && typeof AFFORD_MSGS !== 'undefined') {
    statusEl.className = `afford-status show ${level}`;
    statusEl.textContent = AFFORD_MSGS[level];
  }
}

/* ============================================================
   10. FORM PROGRESS TRACKER
   ============================================================ */
function initFormProgressTracker() {
  const form = document.getElementById('loan-form');
  const progressFill = document.getElementById('form-progress-fill');
  const progressLabel = document.getElementById('progress-label');
  if (!form || !progressFill) return;

  const TOTAL_FIELDS = 12;

  function count() {
    let filled = 0;
    const requiredFields = [
      'Loan_Type', 'Gender', 'Married', 'Dependents', 'Education',
      'Self_Employed', 'Property_Area', 'ApplicantIncome', 'LoanAmount',
      'Loan_Amount_Term', 'Credit_History', 'Has_Existing_Loans'
    ];

    requiredFields.forEach(function (name) {
      const input = form.querySelector(`[name="${name}"]`);
      if (input && String(input.value || '').trim() !== '') {
        filled++;
      }
    });

    const pct = Math.min(Math.round((filled / TOTAL_FIELDS) * 100), 100);
    progressFill.style.width = pct + '%';
    if (progressLabel) {
      progressLabel.textContent = `${filled} / ${TOTAL_FIELDS} ${typeof FIELDS_LABEL !== 'undefined' ? FIELDS_LABEL : 'fields'}`;
    }
  }

  form.querySelectorAll('input, select').forEach(function (el) {
    el.addEventListener('input', count);
    el.addEventListener('change', count);
  });

  count();
}

/* ============================================================
   11. FORM RESET BUTTON
   ============================================================ */
function initFormReset() {
  const resetBtn = document.getElementById('btn-reset-form');
  const form = document.getElementById('loan-form');
  if (!resetBtn || !form) return;

  resetBtn.addEventListener('click', function () {
    form.reset();

    // Reset segmented controls
    document.querySelectorAll('.segment-pill, .segment-pill-mini, .credit-toggle-card').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('input[type="hidden"]').forEach(inp => {
      if (inp.name !== 'lang' && inp.name !== 'csrf_token') inp.value = '';
    });

    // Reset loan-type cards (no default selected)
    document.querySelectorAll('.loan-type-card').forEach(c => {
      c.classList.remove('active');
      c.setAttribute('aria-checked', 'false');
    });

    // Clear term and years display
    const termYearsDisplay = document.getElementById('term-years-display');
    if (termYearsDisplay) termYearsDisplay.textContent = '';

    // Hide existing loans details
    handleExistingLoansToggleUI(false);

    updateLiveAffordability();
    const progressFill = document.getElementById('form-progress-fill');
    if (progressFill) progressFill.style.width = '0%';
  });
}

/* ============================================================
   12. SUBMIT BUTTON LOADING STATE & CLIENT VALIDATION
   ============================================================ */
function initSubmitButtonLoading() {
  const form = document.getElementById('loan-form');
  const btn = document.getElementById('predict-btn');
  if (!form || !btn) return;

  form.addEventListener('submit', function (e) {
    const loanType = form.elements['Loan_Type']?.value;
    const term = form.elements['Loan_Amount_Term']?.value;
    const hasLoans = form.elements['Has_Existing_Loans']?.value;
    const creditHistory = form.elements['Credit_History']?.value;
    const income = parseFloat(String(form.elements['ApplicantIncome']?.value || '').replace(/,/g, ''));
    const loanAmt = parseFloat(String(form.elements['LoanAmount']?.value || '').replace(/,/g, ''));

    if (!loanType) {
      e.preventDefault();
      alert('Please select a Loan Product/Category.');
      document.getElementById('loan-type-grid')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }

    if (!term || parseFloat(term) <= 0) {
      e.preventDefault();
      alert('Please enter a valid loan term in months.');
      document.getElementById('Loan_Amount_Term')?.focus();
      return;
    }

    if (!hasLoans) {
      e.preventDefault();
      alert('Please select whether you have any existing active loans (Yes / No).');
      document.getElementById('Has_Existing_Loans')?.closest('.existing-loans-block')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }

    if (!creditHistory) {
      e.preventDefault();
      alert('Please select your Credit History status (Meets Guidelines / Does Not Meet).');
      document.querySelector('.credit-toggle-grid')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }

    if (isNaN(income) || income < 0) {
      e.preventDefault();
      alert('Please enter a valid monthly applicant income.');
      return;
    }

    if (isNaN(loanAmt) || loanAmt <= 0) {
      e.preventDefault();
      alert('Please enter a valid positive loan amount requested.');
      return;
    }

    const textEl = btn.querySelector('.btn-text');
    const loadEl = btn.querySelector('.btn-loading');
    if (textEl) textEl.style.display = 'none';
    if (loadEl) loadEl.style.display = 'flex';
    btn.disabled = true;
  });
}

/* ============================================================
   13. NAVBAR SCROLL EFFECT
   ============================================================ */
function initNavbarScrollEffect() {
  const navWrapper = document.querySelector('.navbar-wrapper');
  if (!navWrapper) return;

  window.addEventListener('scroll', function () {
    if (window.scrollY > 25) {
      navWrapper.classList.add('scrolled');
    } else {
      navWrapper.classList.remove('scrolled');
    }
  }, { passive: true });
}

/* ============================================================
   14. RESULT PAGE SPEEDOMETER GAUGE
   ============================================================ */
function initSpeedometerGauge() {
  const gaugeArc = document.getElementById('gauge-arc');
  const gaugePercent = document.getElementById('gauge-percent');
  const confFill = document.getElementById('confidence-fill');
  if (!gaugeArc) return;

  const targetValue = parseFloat(gaugeArc.getAttribute('data-value') || '0');
  const TOTAL_ARC = 251.2;

  injectSpeedometerGradients(gaugeArc);

  setTimeout(function () {
    const dashLen = (targetValue / 100) * TOTAL_ARC;
    gaugeArc.style.strokeDasharray = dashLen + ' ' + (TOTAL_ARC - dashLen);

    animateCounter(gaugePercent, 0, targetValue, 1300, '%');

    if (confFill) {
      const targetW = confFill.getAttribute('data-target') || '0';
      confFill.style.width = targetW + '%';
    }
  }, 350);
}

function injectSpeedometerGradients(arcEl) {
  const svg = arcEl.closest('svg');
  if (!svg) return;

  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  defs.innerHTML = `
    <linearGradient id="gaugeGreen" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#10B981" />
      <stop offset="100%" stop-color="#06B6D4" />
    </linearGradient>
    <linearGradient id="gaugeRed" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#EF4444" />
      <stop offset="100%" stop-color="#F43F5E" />
    </linearGradient>
  `;
  svg.insertBefore(defs, svg.firstChild);

  if (arcEl.classList.contains('gauge-green')) {
    arcEl.setAttribute('stroke', 'url(#gaugeGreen)');
  } else {
    arcEl.setAttribute('stroke', 'url(#gaugeRed)');
  }
}

function animateCounter(el, from, to, duration, suffix) {
  if (!el) return;
  const start = performance.now();
  function step(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const val = from + (to - from) * eased;
    el.textContent = val.toFixed(1) + (suffix || '');
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

/* ============================================================
   15. INTERACTIVE "WHAT-IF" SCENARIO SIMULATOR
   ============================================================ */
function initWhatIfSimulator() {
  const simCard = document.getElementById('what-if-card');
  if (!simCard || typeof __BASE_APPLICANT === 'undefined') return;

  const loanSlider = document.getElementById('sim-loan-slider');
  const termSlider = document.getElementById('sim-term-slider');
  const coIncomeSlider = document.getElementById('sim-coincome-slider');
  const creditYesBtn = document.getElementById('sim-credit-yes');
  const creditNoBtn = document.getElementById('sim-credit-no');

  let currentCredit = __BASE_APPLICANT.Credit_History == 1.0 ? 1 : 0;
  let debounceTimer = null;

  function runSimulation() {
    const loanAmt = parseFloat(loanSlider?.value || __BASE_APPLICANT.LoanAmount);
    const term = parseFloat(termSlider?.value || __BASE_APPLICANT.Loan_Amount_Term);
    const coIncome = parseFloat(coIncomeSlider?.value || __BASE_APPLICANT.CoapplicantIncome);

    // Update readout labels
    document.getElementById('sim-loan-val').textContent = '₹ ' + Math.round(loanAmt).toLocaleString('en-IN');
    document.getElementById('sim-term-val').textContent = `${term} months (${(term / 12).toFixed(1)} yrs)`;
    document.getElementById('sim-coincome-val').textContent = '₹ ' + Math.round(coIncome).toLocaleString('en-IN') + ' / mo';
    document.getElementById('sim-credit-val').textContent = currentCredit === 1 ? 'Meets Guidelines (1)' : 'Non-Compliant (0)';

    // Compute live DTI estimate
    const totalIncome = (__BASE_APPLICANT.ApplicantIncome || 0) + coIncome;
    const newEMI = term > 0 ? loanAmt / term : 0;
    const existingEMI = __BASE_APPLICANT.Existing_Monthly_EMI || 0;
    const totalDebt = newEMI + existingEMI;
    const simDTI = totalIncome > 0 ? (totalDebt / totalIncome) * 100 : 0;
    document.getElementById('sim-dti-val').textContent = simDTI.toFixed(1) + '%';

    // Prepare payload
    const payload = Object.assign({}, __BASE_APPLICANT, {
      LoanAmount: String(loanAmt),
      Loan_Amount_Term: String(term),
      CoapplicantIncome: String(coIncome),
      Credit_History: String(currentCredit)
    });

    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(function () {
      const csrfMeta = document.querySelector('meta[name="csrf-token"]');
      const headers = { 'Content-Type': 'application/json' };
      if (csrfMeta && csrfMeta.content) {
        headers['X-CSRF-Token'] = csrfMeta.content;
      }
      fetch('/api/simulate', {
        method: 'POST',
        headers: headers,
        body: JSON.stringify(payload)
      })
      .then(res => res.json())
      .then(data => {
        if (!data.success) return;
        const verdictEl = document.getElementById('sim-verdict-text');
        const probEl = document.getElementById('sim-p-val');
        const p = data.probability !== null ? (data.probability * 100).toFixed(1) : '—';

        if (probEl) probEl.textContent = p + '%';
        if (verdictEl) {
          verdictEl.textContent = data.raw_prediction === 1 ? 'Eligible (Approved)' : 'Not Eligible (Rejected)';
          verdictEl.className = 'sim-outcome-verdict ' + (data.raw_prediction === 1 ? 'verdict-eligible' : 'verdict-ineligible');
        }
      })
      .catch(err => console.error('Sim error:', err));
    }, 180);
  }

  [loanSlider, termSlider, coIncomeSlider].forEach(slider => {
    if (slider) slider.addEventListener('input', runSimulation);
  });

  if (creditYesBtn && creditNoBtn) {
    creditYesBtn.addEventListener('click', function () {
      currentCredit = 1;
      creditYesBtn.classList.add('active');
      creditNoBtn.classList.remove('active');
      runSimulation();
    });
    creditNoBtn.addEventListener('click', function () {
      currentCredit = 0;
      creditNoBtn.classList.add('active');
      creditYesBtn.classList.remove('active');
      runSimulation();
    });
  }
}

/* ============================================================
   16. CONFETTI CELEBRATION (Approval Only)
   ============================================================ */
function initConfettiCelebration() {
  if (!window.__LOAN_APPROVED) return;
  const canvas = document.getElementById('confetti-canvas');
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;

  const pieces = [];
  const colors = ['#4F46E5', '#6366F1', '#10B981', '#06B6D4', '#F59E0B', '#EC4899', '#8B5CF6'];
  const NUM_PIECES = 110;

  for (let i = 0; i < NUM_PIECES; i++) {
    pieces.push({
      x: Math.random() * canvas.width,
      y: -Math.random() * canvas.height * 0.5,
      w: Math.random() * 9 + 5,
      h: Math.random() * 5 + 3,
      color: colors[Math.floor(Math.random() * colors.length)],
      speed: Math.random() * 3 + 1.8,
      rotation: Math.random() * Math.PI * 2,
      rotSpeed: (Math.random() - 0.5) * 0.15,
      drift: (Math.random() - 0.5) * 1.5,
      alpha: 1,
    });
  }

  let frame = 0;
  const MAX_FRAMES = 210;

  function render() {
    if (frame >= MAX_FRAMES) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    pieces.forEach(function (p) {
      p.y += p.speed;
      p.x += p.drift;
      p.rotation += p.rotSpeed;
      if (frame > MAX_FRAMES * 0.6) {
        p.alpha = Math.max(0, p.alpha - 0.012);
      }
      ctx.save();
      ctx.globalAlpha = p.alpha;
      ctx.translate(p.x + p.w / 2, p.y + p.h / 2);
      ctx.rotate(p.rotation);
      ctx.fillStyle = p.color;
      ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      ctx.restore();
    });
    frame++;
    requestAnimationFrame(render);
  }

  setTimeout(() => requestAnimationFrame(render), 300);
}
