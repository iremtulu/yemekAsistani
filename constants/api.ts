import { Platform } from 'react-native';

/** Gelistirme: telefon/emulator ile ayni Wi‑Fi'deki bilgisayarinizin IPv4 adresi (Windows: ipconfig). Yanlis IP = baglanti yok, chat cevap vermez. */
const LOCAL_IP = '10.76.92.199';

export const API_BASE_URL = Platform.select({
  android: `http://${LOCAL_IP}:8000`,
  ios: `http://${LOCAL_IP}:8000`,
  default: 'http://localhost:8000',
});
