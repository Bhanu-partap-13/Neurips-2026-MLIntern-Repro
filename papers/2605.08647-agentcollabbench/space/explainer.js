const items = [...document.querySelectorAll('[data-layout]')];
for (const button of items) button.addEventListener('click', () => {
  for (const item of items) item.setAttribute('aria-pressed', String(item === button));
  const image = document.querySelector('#layout-image');
  image.src = `figures/${button.dataset.layout}.svg`;
  image.alt = button.dataset.alt;
  document.querySelector('#layout-description').textContent = `${button.textContent}: ${button.dataset.alt}`;
  document.querySelector('#layout-download').href = image.getAttribute('src');
});
