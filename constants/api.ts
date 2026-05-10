import { Platform } from 'react-native';

const LOCAL_IP = '10.27.162.199';

export const API_BASE_URL = Platform.select({
  android: `http://${LOCAL_IP}:8000`,
  ios: `http://${LOCAL_IP}:8000`,
  default: 'http://localhost:8000',
});
