// Видео остаётся в браузере. Модель получает отдельные JPEG-кадры без звука.
export default function camera({ parentElement, data, setTriggerValue }) {
    const video = parentElement.querySelector("video");
    const overlay = parentElement.querySelector("canvas");
    const status = parentElement.querySelector("[role=status]");
    const ctx = overlay.getContext("2d");
    if (data.size) {
        [overlay.width, overlay.height] = data.size;
        ctx.font = "bold 19px sans-serif";
        for (const mark of data.marks) {
            const [x, y, r, b] = mark.box;
            ctx.lineWidth = 3;
            ctx.strokeStyle = mark.person ? "#86cbff" : "#54efb2";
            ctx.strokeRect(x, y, r-x, b-y);
            const w = ctx.measureText(mark.text).width + 16;
            const px = Math.max(0, Math.min(x, overlay.width - w));
            const py = y >= 30 ? y - 30 : y;
            ctx.fillStyle = ctx.strokeStyle;
            ctx.fillRect(px, py, w, 30);
            ctx.fillStyle = "#102c25";
            ctx.fillText(mark.text, px+8, py+22);
        }
    }
    if (video.session) {
        video.session.send = setTriggerValue;
        video.session.received = data.received;
        return;
    }
    const session = { send: setTriggerValue, sent: data.received, received: data.received };
    video.session = session;
    const scratch = document.createElement("canvas");
    const buffer = scratch.getContext("2d");
    // Сразу прекращаем передачу, не дожидаясь ответа сервера на последний кадр.
    function stopClick(event) {
        if (event.target.closest?.(".st-key-stop_monitor button")) stop();
    }
    function stop() {
        session.stopped = true;
        clearInterval(session.timer);
        document.removeEventListener("click", stopClick, true);
        if (video.srcObject) video.srcObject.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        window.removeEventListener("pagehide", stop);
    }
    window.addEventListener("pagehide", stop);
    document.addEventListener("click", stopClick, true);
    async function start() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: {ideal: 960}, height: {ideal: 540} }, audio: false
            });
            video.srcObject = stream;
            if (session.stopped || !video.isConnected) return stop();
            await video.play();
            if (session.stopped) return stop();
            session.timer = setInterval(() => {
                if (!video.isConnected) return stop();
                if (video.readyState < 2 || document.hidden || !video.getClientRects().length) return;
                // Не накапливаем старые кадры на медленном соединении.
                const now = performance.now();
                if (session.sent - session.received >= 2 && now - session.last < 1800) return;
                const scale = Math.min(1, 800/Math.max(video.videoWidth, video.videoHeight));
                scratch.width = 2 * Math.floor(video.videoWidth * scale / 2);
                scratch.height = 2 * Math.floor(video.videoHeight * scale / 2);
                buffer.drawImage(video, 0, 0, scratch.width, scratch.height);
                session.last = now;
                session.sent = Math.min(session.sent + 1, session.received + 2);
                session.send("packet", scratch.toDataURL("image/jpeg", .87).split(",")[1]);
            }, 170);
        } catch (error) {
            stop();
            status.textContent = error.name === "NotAllowedError"
                ? "Разрешите доступ к камере в браузере, затем остановите и повторите запуск."
                : "Камера недоступна. Проверьте подключение и закройте другие приложения с камерой.";
        }
    }
    start();
    return () => { if (!video.isConnected) stop(); };
}
