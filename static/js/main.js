/* ── Drag & Drop + Preview ────────────────────────────────────────────── */
const dropZone    = document.getElementById('dropZone');
const fileInput   = document.getElementById('fileInput');
const previewCont = document.getElementById('preview-container');
const previewImg  = document.getElementById('previewImg');
const fileNameEl  = document.getElementById('fileName');
const submitBtn   = document.getElementById('submitBtn');
const form        = document.getElementById('uploadForm');

// Click on drop zone → open file dialog
dropZone.addEventListener('click', () => fileInput.click());

// Drag events
dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

// File input change
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  const allowed = ['image/jpeg', 'image/png', 'image/webp'];
  if (!allowed.includes(file.type)) {
    alert('Please upload a JPG, PNG, or WEBP image.');
    return;
  }
  // Transfer to fileInput if dropped
  const dt = new DataTransfer();
  dt.items.add(file);
  fileInput.files = dt.files;

  // Show preview
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src   = e.target.result;
    fileNameEl.textContent = file.name;
    dropZone.style.display    = 'none';
    previewCont.style.display = 'block';
  };
  reader.readAsDataURL(file);
}

// Loader on submit
form.addEventListener('submit', () => {
  submitBtn.textContent = '⏳ Analysing…';
  submitBtn.disabled    = true;
});
