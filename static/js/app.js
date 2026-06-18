
document.querySelectorAll('.player-card').forEach(function (card) {
    card.addEventListener('click', function () {
        const value = this.dataset.value;
        document.getElementById('player_turn').value = value;
        document.querySelectorAll('.player-card').forEach(function (c) {
            const active = c.dataset.value === value;
            c.classList.toggle('active', active);
            c.querySelector('.player-status').textContent = active ? '► SELECTED' : 'TAP TO SELECT';
        });
    });
});

document.getElementById('analyzeForm').addEventListener('submit', async function (e) {
    e.preventDefault();
    document.getElementById('result').style.display = 'none';
    document.getElementById('error').textContent = '';

    const formData = new FormData(this);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();

        if (data.error) {
            document.getElementById('error').textContent = data.error;
        } else {
            const movesDiv = document.getElementById('moves');
            movesDiv.innerHTML = data.best_move
                .map(m => `<p class="move-line">${m}</p>`)
                .join('');
            document.getElementById('probability').textContent =
                `Win probability: ${data.win_probability}%`;
            document.getElementById('result').style.display = 'block';
        }
    } catch (err) {
        document.getElementById('error').textContent = 'Request failed: ' + err.message;
    }
});
