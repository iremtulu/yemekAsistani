import { CameraView, useCameraPermissions } from 'expo-camera';
import React, { useRef, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, TouchableOpacity, View } from 'react-native';

import { API_BASE_URL } from '@/constants/api';

export default function Index() {
  const [permission, requestPermission] = useCameraPermissions();
  const [prediction, setPrediction] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const cameraRef = useRef<any>(null);

  // Fotoğraf Çek ve Backend'e Gönder
  const identifyDessert = async () => {
    if (cameraRef.current) {
      setLoading(true);
      setPrediction(null);
      try {
        // 1. Fotoğrafı çek (quality: 0.5 yaparak veriyi küçültüyoruz)
        const photo = await cameraRef.current.takePictureAsync({ quality: 0.5 });

        // 2. Form verisi hazırla
        const formData = new FormData();
        formData.append('file', {
          uri: photo.uri,
          name: 'photo.jpg',
          type: 'image/jpeg',
        } as any);

        const response = await fetch(`${API_BASE_URL}/predict`, {
          method: 'POST',
          body: formData,
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        });

        const data = await response.json();

        // 4. Sonucu ekrana yazdır
        if (data.dessert) {
          const confidencePercent = (data.confidence * 100).toFixed(1);
          setPrediction(`${data.dessert} (%${confidencePercent})`);
        } else if (data.error) {
          setPrediction("Sunucu Hatası: " + data.error);
        }

      } catch (error) {
        console.error("Bağlantı Hatası:", error);
        setPrediction("Sunucuya bağlanılamadı!");
      } finally {
        setLoading(false);
      }
    }
  };

  if (!permission || !permission.granted) {
    return (
      <View style={styles.container}>
        <Text style={styles.infoText}>Kamera izni gerekiyor.</Text>
        <TouchableOpacity onPress={requestPermission} style={styles.button}>
          <Text style={styles.buttonText}>İzin Ver</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <CameraView style={styles.camera} ref={cameraRef}>
        <View style={styles.overlay}>
          {prediction && (
            <View style={styles.resultBadge}>
              <Text style={styles.resultText}>{prediction}</Text>
            </View>
          )}

          <TouchableOpacity
            style={styles.captureButton}
            onPress={identifyDessert}
            disabled={loading}
          >
            {loading ? (
              <ActivityIndicator color="white" size="large" />
            ) : (
              <View style={styles.innerCircle} />
            )}
          </TouchableOpacity>
        </View>
      </CameraView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000' },
  camera: { flex: 1 },
  overlay: { flex: 1, justifyContent: 'space-between', alignItems: 'center', padding: 40 },
  resultBadge: { backgroundColor: 'rgba(0,0,0,0.8)', padding: 15, borderRadius: 20, marginTop: 50 },
  resultText: { color: '#fff', fontSize: 20, fontWeight: 'bold', textAlign: 'center' },
  captureButton: { width: 80, height: 80, borderRadius: 40, borderWidth: 5, borderColor: '#fff', justifyContent: 'center', alignItems: 'center', marginBottom: 20 },
  innerCircle: { width: 60, height: 60, borderRadius: 30, backgroundColor: '#fff' },
  button: { backgroundColor: '#007AFF', padding: 15, borderRadius: 10, marginTop: 20 },
  buttonText: { color: 'white', fontWeight: 'bold' },
  infoText: { color: 'white', textAlign: 'center', padding: 20 }
});