import React, { useCallback, useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import {
  ACTIVITY_LABELS,
  ActivityLevel,
  DIET_LABELS,
  DietPreference,
  DietGoal,
  GOAL_LABELS,
  Gender,
  UserProfile,
  calculateDailyCalories,
  useProfile,
} from '@/hooks/use-profile';

const GENDER_OPTIONS: { value: Gender; label: string }[] = [
  { value: 'male', label: 'Erkek' },
  { value: 'female', label: 'Kadin' },
];

const ACTIVITY_OPTIONS: { value: ActivityLevel; label: string }[] = (
  Object.entries(ACTIVITY_LABELS) as [ActivityLevel, string][]
).map(([value, label]) => ({ value, label }));

const DIET_OPTIONS: { value: DietPreference; label: string }[] = (
  Object.entries(DIET_LABELS) as [DietPreference, string][]
).map(([value, label]) => ({ value, label }));

const GOAL_OPTIONS: { value: DietGoal; label: string; icon: string }[] = [
  { value: 'lose', label: GOAL_LABELS.lose, icon: '📉' },
  { value: 'maintain', label: GOAL_LABELS.maintain, icon: '⚖️' },
  { value: 'gain', label: GOAL_LABELS.gain, icon: '📈' },
];

export default function ProfileScreen() {
  const insets = useSafeAreaInsets();
  const { profile, loaded, saveProfile } = useProfile();
  const [form, setForm] = useState<UserProfile>(profile);
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    if (loaded) setForm(profile);
  }, [loaded, profile]);

  const update = useCallback(<K extends keyof UserProfile>(key: K, val: UserProfile[K]) => {
    setForm((prev) => ({ ...prev, [key]: val }));
    setDirty(true);
  }, []);

  const computedCalories = calculateDailyCalories(
    form.gender,
    form.weight_kg,
    form.height_cm,
    form.age,
    form.activity_level,
  );

  const handleSave = useCallback(async () => {
    if (form.age < 10 || form.age > 120) {
      Alert.alert('Hata', 'Yas 10-120 arasinda olmalidir.');
      return;
    }
    if (form.height_cm < 100 || form.height_cm > 250) {
      Alert.alert('Hata', 'Boy 100-250 cm arasinda olmalidir.');
      return;
    }
    if (form.weight_kg < 30 || form.weight_kg > 300) {
      Alert.alert('Hata', 'Kilo 30-300 kg arasinda olmalidir.');
      return;
    }
    const toSave: UserProfile = { ...form, daily_calorie_target: computedCalories };
    await saveProfile(toSave);
    setDirty(false);
    Alert.alert('Kaydedildi', 'Profil bilgilerin guncellendi.');
  }, [form, computedCalories, saveProfile]);

  if (!loaded) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color="#16a34a" />
      </View>
    );
  }

  return (
    <View style={styles.root}>
      <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
        <Text style={styles.headerTitle}>Profil</Text>
        <Text style={styles.headerSub}>Kisisel bilgilerin ve hedefin</Text>
      </View>

      <ScrollView
        style={styles.scroll}
        contentContainerStyle={styles.scrollContent}
        keyboardShouldPersistTaps="handled"
      >
        {/* Calorie Target Card */}
        <View style={styles.calorieCard}>
          <Text style={styles.calorieLabel}>Gunluk Kalori Hedefin</Text>
          <Text style={styles.calorieValue}>{computedCalories}</Text>
          <Text style={styles.calorieUnit}>kcal / gun</Text>
        </View>

        {/* Personal Info */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Kisisel Bilgiler</Text>

          <Text style={styles.label}>Isim</Text>
          <TextInput
            style={styles.textInput}
            value={form.name}
            onChangeText={(v) => update('name', v)}
            placeholder="Adiniz (opsiyonel)"
            placeholderTextColor="#9ca3af"
          />

          <Text style={styles.label}>Yas</Text>
          <TextInput
            style={styles.textInput}
            value={form.age > 0 ? String(form.age) : ''}
            onChangeText={(v) => update('age', parseInt(v, 10) || 0)}
            keyboardType="numeric"
            placeholder="25"
            placeholderTextColor="#9ca3af"
          />

          <Text style={styles.label}>Cinsiyet</Text>
          <View style={styles.optionRow}>
            {GENDER_OPTIONS.map((opt) => (
              <Pressable
                key={opt.value}
                style={[styles.optionBtn, form.gender === opt.value && styles.optionBtnActive]}
                onPress={() => update('gender', opt.value)}
              >
                <Text
                  style={[
                    styles.optionText,
                    form.gender === opt.value && styles.optionTextActive,
                  ]}
                >
                  {opt.label}
                </Text>
              </Pressable>
            ))}
          </View>

          <Text style={styles.label}>Boy (cm)</Text>
          <TextInput
            style={styles.textInput}
            value={form.height_cm > 0 ? String(form.height_cm) : ''}
            onChangeText={(v) => update('height_cm', parseInt(v, 10) || 0)}
            keyboardType="numeric"
            placeholder="170"
            placeholderTextColor="#9ca3af"
          />

          <Text style={styles.label}>Kilo (kg)</Text>
          <TextInput
            style={styles.textInput}
            value={form.weight_kg > 0 ? String(form.weight_kg) : ''}
            onChangeText={(v) => update('weight_kg', parseInt(v, 10) || 0)}
            keyboardType="numeric"
            placeholder="70"
            placeholderTextColor="#9ca3af"
          />
        </View>

        {/* Activity Level */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Aktivite Seviyesi</Text>
          {ACTIVITY_OPTIONS.map((opt) => (
            <Pressable
              key={opt.value}
              style={[
                styles.radioRow,
                form.activity_level === opt.value && styles.radioRowActive,
              ]}
              onPress={() => update('activity_level', opt.value)}
            >
              <View
                style={[
                  styles.radioCircle,
                  form.activity_level === opt.value && styles.radioCircleActive,
                ]}
              >
                {form.activity_level === opt.value && <View style={styles.radioDot} />}
              </View>
              <Text
                style={[
                  styles.radioLabel,
                  form.activity_level === opt.value && styles.radioLabelActive,
                ]}
              >
                {opt.label}
              </Text>
            </Pressable>
          ))}
        </View>

        {/* Diet Goal */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Hedefin</Text>
          <Text style={styles.goalHint}>Takip ekraninda gosterilen metrik buna gore belirlenir</Text>
          {GOAL_OPTIONS.map((opt) => (
            <Pressable
              key={opt.value}
              style={[styles.goalRow, form.diet_goal === opt.value && styles.goalRowActive]}
              onPress={() => update('diet_goal', opt.value)}
            >
              <Text style={styles.goalIcon}>{opt.icon}</Text>
              <Text style={[styles.goalLabel, form.diet_goal === opt.value && styles.goalLabelActive]}>
                {opt.label}
              </Text>
              {form.diet_goal === opt.value && <Text style={styles.goalCheck}>✓</Text>}
            </Pressable>
          ))}
        </View>

        {/* Diet Preference */}
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Diyet Tercihi</Text>
          <View style={styles.dietGrid}>
            {DIET_OPTIONS.map((opt) => (
              <Pressable
                key={opt.value}
                style={[
                  styles.dietChip,
                  form.diet_preference === opt.value && styles.dietChipActive,
                ]}
                onPress={() => update('diet_preference', opt.value)}
              >
                <Text
                  style={[
                    styles.dietChipText,
                    form.diet_preference === opt.value && styles.dietChipTextActive,
                  ]}
                >
                  {opt.label}
                </Text>
              </Pressable>
            ))}
          </View>
        </View>

        {/* Save Button */}
        <Pressable
          style={[styles.saveBtn, !dirty && styles.saveBtnDisabled]}
          onPress={handleSave}
          disabled={!dirty}
        >
          <Text style={styles.saveBtnText}>{dirty ? 'Kaydet' : 'Kaydedildi'}</Text>
        </Pressable>

        <View style={{ height: 40 }} />
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#f8faf8' },
  loadingContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },

  header: { backgroundColor: '#16a34a', paddingHorizontal: 20, paddingBottom: 14 },
  headerTitle: { color: '#fff', fontSize: 22, fontWeight: '700' },
  headerSub: { color: 'rgba(255,255,255,0.8)', fontSize: 13, marginTop: 2 },

  scroll: { flex: 1 },
  scrollContent: { padding: 16 },

  // Calorie card
  calorieCard: {
    backgroundColor: '#16a34a',
    borderRadius: 20,
    padding: 24,
    alignItems: 'center',
    marginBottom: 16,
  },
  calorieLabel: { color: 'rgba(255,255,255,0.85)', fontSize: 14, fontWeight: '500' },
  calorieValue: { color: '#fff', fontSize: 48, fontWeight: '800', marginVertical: 4 },
  calorieUnit: { color: 'rgba(255,255,255,0.7)', fontSize: 14 },

  // Cards
  card: {
    backgroundColor: '#fff',
    borderRadius: 16,
    padding: 18,
    marginBottom: 16,
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  cardTitle: { fontSize: 17, fontWeight: '700', color: '#1f2937', marginBottom: 14 },

  label: { fontSize: 13, fontWeight: '600', color: '#6b7280', marginBottom: 6, marginTop: 12 },
  textInput: {
    backgroundColor: '#f3f4f6',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
    color: '#1f2937',
  },

  // Gender toggle
  optionRow: { flexDirection: 'row', gap: 10 },
  optionBtn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 12,
    backgroundColor: '#f3f4f6',
    alignItems: 'center',
  },
  optionBtnActive: { backgroundColor: '#16a34a' },
  optionText: { fontSize: 15, fontWeight: '600', color: '#6b7280' },
  optionTextActive: { color: '#fff' },

  // Activity radio
  radioRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 12,
    paddingHorizontal: 12,
    borderRadius: 12,
    marginBottom: 6,
    backgroundColor: '#f9fafb',
  },
  radioRowActive: { backgroundColor: '#e8f5e9' },
  radioCircle: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 2,
    borderColor: '#d1d5db',
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  radioCircleActive: { borderColor: '#16a34a' },
  radioDot: { width: 12, height: 12, borderRadius: 6, backgroundColor: '#16a34a' },
  radioLabel: { fontSize: 14, color: '#4b5563', flex: 1 },
  radioLabelActive: { color: '#15803d', fontWeight: '600' },

  // Diet chips
  dietGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  dietChip: {
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 20,
    backgroundColor: '#f3f4f6',
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  dietChipActive: { backgroundColor: '#16a34a', borderColor: '#16a34a' },
  dietChipText: { fontSize: 14, fontWeight: '500', color: '#6b7280' },
  dietChipTextActive: { color: '#fff' },

  // Goal
  goalHint: { fontSize: 12, color: '#9ca3af', marginBottom: 12 },
  goalRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 14,
    paddingHorizontal: 14,
    borderRadius: 12,
    marginBottom: 8,
    backgroundColor: '#f9fafb',
    borderWidth: 2,
    borderColor: 'transparent',
  },
  goalRowActive: { backgroundColor: '#f0fdf4', borderColor: '#16a34a' },
  goalIcon: { fontSize: 22, marginRight: 12 },
  goalLabel: { fontSize: 15, fontWeight: '600', color: '#4b5563', flex: 1 },
  goalLabelActive: { color: '#15803d' },
  goalCheck: { fontSize: 18, color: '#16a34a', fontWeight: '800' },

  // Save
  saveBtn: {
    backgroundColor: '#16a34a',
    borderRadius: 14,
    paddingVertical: 16,
    alignItems: 'center',
    marginTop: 8,
  },
  saveBtnDisabled: { backgroundColor: '#9ca3af' },
  saveBtnText: { color: '#fff', fontSize: 16, fontWeight: '700' },
});
