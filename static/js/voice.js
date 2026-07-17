let recognition;

if ('webkitSpeechRecognition' in window) {
  console.log("✅ Speech recognition supported in this browser.");
  recognition = new webkitSpeechRecognition();
  recognition.lang = 'en-US';
  recognition.interimResults = false;
  recognition.continuous = false;

  recognition.onstart = function () {
    console.log("🎤 Listening...");
    document.getElementById('voiceBtn').classList.add('listening');
  };

  recognition.onend = function () {
    console.log("🛑 Stopped listening.");
    document.getElementById('voiceBtn').classList.remove('listening');
  };

  recognition.onresult = function (event) {
    const transcript = event.results[0][0].transcript;
    console.log("🗣️ Transcript:", transcript);
    document.getElementById('text').value = transcript;
  };

  recognition.onerror = function (event) {
    console.error("⚠️ Voice recognition error:", event.error);
    document.getElementById('voiceBtn').classList.remove('listening');
    alert('Voice recognition error: ' + event.error);
  };
} else {
  console.warn("❌ Speech recognition not supported in this browser.");
  alert("Speech recognition not supported. Please use Google Chrome.");
}

function startVoiceInput() {
  if (recognition) {
    try {
      recognition.start();
      console.log("🎬 Recognition started...");
    } catch (e) {
      console.error("❌ Error starting recognition:", e);
    }
  } else {
    alert("Speech recognition is not available in your browser.");
  }
}
