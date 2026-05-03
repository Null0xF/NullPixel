# NULLPIXEL | Neural Face Anonymizer

NULLPIXEL è uno strumento professionale di anonimizzazione in tempo reale basato su intelligenza artificiale. Progettato per garantire la privacy durante feed video live, il sistema rileva i volti in tutte le direzioni e applica filtri di pixelatura e rimozione dello sfondo con prestazioni elevate.

## 🚀 Caratteristiche Principali

- **Face Detection Multi-Angolo**: Grazie al motore YuNet, il sistema rileva i volti frontalmente, di profilo e con diverse inclinazioni.
- **Supporto Multi-Volto**: Rilevamento e pixelatura simultanea di più persone presenti nell'inquadratura.
- **Pixelatura Adattiva**: Effetto pixel "hard" (nearest-neighbor) con densità regolabile in tempo reale.
- **Background Blackout**: Rimozione dello sfondo tramite segmentazione neurale della sagoma (Selfie Segmentation).
- **HUD HUD (Heads-Up Display)**: Interfaccia futuristica integrata con telemetria FPS e indicatori di stato.
- **Cross-Compatibility**: Ottimizzato per Python 3.13 e Windows, utilizzando modelli ONNX per la massima stabilità.

## 🛠️ Architettura Tecnica

Il progetto è stato sviluppato per superare i limiti di compatibilità delle librerie standard (come MediaPipe legacy) sulle versioni più recenti di Python.

### Componenti Core:
1. **Rilevamento Volto (YuNet)**: Utilizziamo un modello di deep learning leggero ed efficiente (`face_detection_yunet.onnx`) integrato tramite il modulo DNN di OpenCV. Questo permette un tracciamento fluido a 30+ FPS.
2. **Segmentazione Sagoma (Selfie Segmentation)**: Un modello neurale (`selfie_segmentation.onnx`) analizza ogni frame per generare una maschera binaria della persona, permettendo di oscurare lo sfondo senza intaccare il soggetto.
3. **Elaborazione Immagini**: Utilizziamo NumPy e OpenCV per manipolazioni veloci dei pixel e overlay grafici.

## 📦 Installazione

1. **Clona o scarica la cartella del progetto.**
2. **Installa le dipendenze**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Modelli**: Assicurati che i file `face_detection_yunet.onnx` e `selfie_segmentation.onnx` siano nella stessa cartella dello script (vengono scaricati automaticamente alla prima configurazione dell'assistente).

## 🎮 Comandi e Utilizzo

Avvia l'applicazione con:
```bash
python nullpixel.py
```

### Controlli da Tastiera:
| Tasto | Azione |
| :--- | :--- |
| **P** | Attiva/Disattiva la pixelatura del volto |
| **B** | Attiva/Disattiva la rimozione dello sfondo (Blackout) |
| **H** | Mostra/Nascondi l'interfaccia HUD (scritte) |
| **D** | Attiva la modalità Debug (mostra bounding box e score) |
| **+ / -** | Aumenta o diminuisce la densità della pixelatura |
| **ESC** | Chiude l'applicazione |

## 🛡️ Privacy e Sicurezza
Tutta l'elaborazione avviene **localmente** sul tuo computer. Nessun dato video viene inviato a server esterni o cloud. Il sistema è progettato per essere un "Neural Shield" per la tua identità digitale.

---
*Sviluppato da NullTrace Systems // Neural Anonymization Division*
