# Arquitectura

Un bucle (`main.py`): lee la cámara, corrige la distorsión y, según el estado, ejecuta la seguridad
o el sistema propuesto.

```
cámara → distorsión ─┬─ bloqueado → cartas → decodificador ───────────┐
                     └─ armado    → pelota → tracker → control de tiro ┴→ pantalla
```

| Módulo | Qué hace |
|---|---|
| `camera.py` | Captura en un hilo aparte |
| `calib.py` | Calibración de Zhang y corrección de distorsión |
| `cards.py`, `card_symbols.py` | Detectar y clasificar las cartas |
| `decoder.py` | 4 cartas en orden → armado |
| `ball_detector.py` | Pelota de tenis por color (HSV) |
| `tracking.py` | Kalman + asociación húngara |
| `fire_control.py` | Objetivo, adelanto y disparo |
| `turret_view.py` | Dibuja la torreta |
| `yolo_detector.py`, `yolo_tracking.py` | Modo YOLO |
| `hud.py` | Paneles, FPS y botones |
| `settings.py` | Carga de `config/config.yaml` |

## Seguridad

- **Cartas:** umbral adaptativo → contornos de 4 vértices con hueco → homografía → símbolo.
- **Decodificador:** una carta cuenta si aparece en 6 de los últimos 10 fotogramas.
- El código solo se comprueba tras la cuarta carta; 3 fallos bloquean 10, 20 y 40 s.
- La carta X o la tecla `r` borran la secuencia.

## Sistema propuesto

- **Detección:** HSV → máscara → morfología → formas redondas.
- **Tracker:** Kalman de velocidad constante por objetivo, distancia de Mahalanobis y algoritmo
  húngaro; una pelota tapada se sigue con la predicción.
- **Control de tiro:** apunta al enemigo adelantándose a su movimiento y dispara al quedar alineado.
- **Modo manual:** se apunta con el ratón y se dispara con un clic.
- **YOLO:** red en su propio hilo; sus cajas reciben un id por solapamiento, sin Kalman.

## Ideas clave

- Ningún parámetro está en el código: todo vive en `config/config.yaml`.
- `decoder`, `tracking` y `fire_control` no usan OpenCV: la lógica está separada del dibujo.
- La cámara y YOLO van en hilos propios, así el vídeo no espera.
- La torreta es un modelo 3D descargado (Kenney, CC0) proyectado con la $K$ de la calibración.
