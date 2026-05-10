import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  KeyboardAvoidingView,
  Modal,
  PanResponder,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useFocusEffect } from '@react-navigation/core';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { API_BASE_URL } from '@/constants/api';
import { MEAL_PLAN_KEY, MEAL_COMPLETIONS_KEY, DIET_START_KEY } from '@/constants/storage-keys';
import { useProfile, ACTIVITY_LABELS, ActivityLevel } from '@/hooks/use-profile';

// ── Constants ────────────────────────────────────────────────────────────────

const DAY_NAMES = ['Pazartesi', 'Sali', 'Carsamba', 'Persembe', 'Cuma', 'Cumartesi', 'Pazar'];
const DAY_SHORT = ['Pzt', 'Sal', 'Car', 'Per', 'Cum', 'Cmt', 'Paz'];

const MEAL_KEYS = ['kahvalti', 'ara_ogun_1', 'ogle', 'ara_ogun_2', 'aksam', 'gece'] as const;
const MEAL_LABELS: Record<string, string> = {
  kahvalti: 'Kahvalti',
  ara_ogun_1: 'Kusluk Ara Ogun',
  ogle: 'Ogle Yemegi',
  ara_ogun_2: 'Ikindi Ara Ogun',
  aksam: 'Aksam Yemegi',
  gece: 'Gece Atistirmasi',
};
const MEAL_ICONS: Record<string, string> = {
  kahvalti: '🌅',
  ara_ogun_1: '🍎',
  ogle: '🍽️',
  ara_ogun_2: '🥜',
  aksam: '🌙',
  gece: '🍵',
};

const GOAL_OPTIONS = [
  { id: 'lose', label: 'Kilo Vermek', icon: '📉' },
  { id: 'maintain', label: 'Kiloyu Korumak', icon: '⚖️' },
  { id: 'gain', label: 'Kilo Almak', icon: '📈' },
  { id: 'muscle', label: 'Kas Yapmak', icon: '💪' },
];

const ALLERGEN_OPTIONS = [
  { id: 'gluten', label: 'Gluten' },
  { id: 'laktoz', label: 'Laktoz' },
  { id: 'findik', label: 'Findik / Kuruyemis' },
  { id: 'yumurta', label: 'Yumurta' },
  { id: 'deniz_urunleri', label: 'Deniz Urunleri' },
  { id: 'soya', label: 'Soya' },
];

const HEALTH_OPTIONS = [
  { id: 'diyabet', label: 'Diyabet (Seker Hastaligi)' },
  { id: 'tansiyon', label: 'Yuksek Tansiyon' },
  { id: 'kolesterol', label: 'Yuksek Kolesterol' },
  { id: 'mide', label: 'Mide / Reflü Rahatsizligi' },
];

const ACTIVITY_OPTIONS: { id: ActivityLevel; label: string }[] = (
  Object.entries(ACTIVITY_LABELS) as [ActivityLevel, string][]
).map(([id, label]) => ({ id, label }));

const TOTAL_STEPS = 6;

// ── Types ────────────────────────────────────────────────────────────────────

interface WizardData {
  age: number;
  gender: string;
  height_cm: number;
  weight_kg: number;
  goal: string;
  allergens: string[];
  disliked_foods: string;
  health_conditions: string[];
  activity_level: string;
}

interface FoodItem {
  name: string;
  grams: number;
  calories: number;
}

interface MealData {
  items: FoodItem[];
  total_calories: number;
}

interface DayPlan {
  day: number;
  note?: string;
  meals: Record<string, MealData>;
  total_calories: number;
}

interface ExtraFood {
  id: string;
  name: string;
  grams: number;
  calories: number;
  loading?: boolean;
}

interface MealLog {
  skippedIndices: number[];
  extras: ExtraFood[];
}

type CompletionMap = Record<number, Record<string, MealLog>>;

type ScreenState = 'idle' | 'wizard' | 'loading' | 'result';

// ── Component ────────────────────────────────────────────────────────────────

export default function DietScreen() {
  const insets = useSafeAreaInsets();
  const { profile } = useProfile();

  const [screen, setScreen] = useState<ScreenState>('idle');
  const [step, setStep] = useState(0);
  const [plan, setPlan] = useState<DayPlan[]>([]);
  const todayIndex = (new Date().getDay() + 6) % 7; // Mon=0 ... Sun=6
  const [selectedDay, setSelectedDay] = useState(todayIndex);

  const [completions, setCompletions] = useState<CompletionMap>({});
  const [editingMeal, setEditingMeal] = useState<{ day: number; key: string } | null>(null);

  const [wizard, setWizard] = useState<WizardData>({
    age: 25,
    gender: 'male',
    height_cm: 170,
    weight_kg: 70,
    goal: 'maintain',
    allergens: [],
    disliked_foods: '',
    health_conditions: [],
    activity_level: 'moderate',
  });

  // Load saved plan & completions on mount
  useEffect(() => {
    (async () => {
      try {
        const [savedPlan, savedComp] = await Promise.all([
          AsyncStorage.getItem(MEAL_PLAN_KEY),
          AsyncStorage.getItem(MEAL_COMPLETIONS_KEY),
        ]);
        if (savedPlan) {
          const parsed = JSON.parse(savedPlan);
          if (Array.isArray(parsed) && parsed.length > 0) {
            setPlan(parsed);
          }
        }
        if (savedComp) {
          setCompletions(JSON.parse(savedComp));
        }
      } catch { /* ignore */ }
    })();
  }, []);

  // Persist completions whenever they change
  useEffect(() => {
    if (Object.keys(completions).length > 0) {
      AsyncStorage.setItem(MEAL_COMPLETIONS_KEY, JSON.stringify(completions)).catch(() => {});
    }
  }, [completions]);

  // Check if tracker sent us a day to navigate to
  useFocusEffect(
    useCallback(() => {
      (async () => {
        const dayStr = await AsyncStorage.getItem('@app:selected_day');
        if (dayStr !== null) {
          await AsyncStorage.removeItem('@app:selected_day');
          const dayIdx = parseInt(dayStr, 10);
          if (!isNaN(dayIdx) && dayIdx >= 0 && dayIdx < 7 && plan.length > 0) {
            setSelectedDay(dayIdx);
            setScreen('result');
          }
        }
      })();
    }, [plan.length]),
  );

  const startWizard = useCallback(() => {
    setWizard({
      age: profile.age || 25,
      gender: profile.gender || 'male',
      height_cm: profile.height_cm || 170,
      weight_kg: profile.weight_kg || 70,
      goal: 'maintain',
      allergens: [],
      disliked_foods: '',
      health_conditions: [],
      activity_level: profile.activity_level || 'moderate',
    });
    setStep(0);
    setScreen('wizard');
  }, [profile]);

  const nextStep = useCallback(() => {
    if (step < TOTAL_STEPS - 1) {
      setStep((s) => s + 1);
    }
  }, [step]);

  const prevStep = useCallback(() => {
    if (step > 0) {
      setStep((s) => s - 1);
    } else {
      setScreen('idle');
    }
  }, [step]);

  const toggleArrayItem = useCallback(
    (field: 'allergens' | 'health_conditions', item: string) => {
      setWizard((prev) => {
        const arr = prev[field];
        return {
          ...prev,
          [field]: arr.includes(item) ? arr.filter((a) => a !== item) : [...arr, item],
        };
      });
    },
    [],
  );

  const submitPlan = useCallback(async () => {
    setScreen('loading');
    try {
      const res = await fetch(`${API_BASE_URL}/diet-plan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(wizard),
      });
      const data = await res.json();
      if (data.plan && data.plan.length > 0) {
        setPlan(data.plan);
        setSelectedDay(todayIndex);
        setCompletions({});
        await AsyncStorage.setItem(MEAL_PLAN_KEY, JSON.stringify(data.plan));
        await AsyncStorage.setItem(MEAL_COMPLETIONS_KEY, JSON.stringify({}));
        await AsyncStorage.setItem(DIET_START_KEY, new Date().toISOString().slice(0, 10));
        setScreen('result');
      } else {
        Alert.alert('Hata', data.error || 'Plan olusturulamadi. Tekrar deneyin.');
        setScreen('wizard');
      }
    } catch {
      Alert.alert('Hata', 'Backend baglantisi basarisiz.');
      setScreen('wizard');
    }
  }, [wizard]);

  const getMealLog = useCallback(
    (day: number, key: string): MealLog =>
      completions[day]?.[key] ?? { skippedIndices: [], extras: [] },
    [completions],
  );

  const setMealLog = useCallback((day: number, key: string, log: MealLog) => {
    setCompletions((prev) => ({
      ...prev,
      [day]: { ...prev[day], [key]: log },
    }));
  }, []);

  const markMealComplete = useCallback((day: number, key: string) => {
    setCompletions((prev) => {
      const existing = prev[day]?.[key];
      if (existing) return prev;
      return {
        ...prev,
        [day]: { ...prev[day], [key]: { skippedIndices: [], extras: [] } },
      };
    });
  }, []);

  const getAdjustedMealCal = useCallback(
    (day: number, key: string, meal: MealData): number => {
      const log = getMealLog(day, key);
      const eatenCal = meal.items.reduce(
        (s, item, idx) => s + (log.skippedIndices.includes(idx) ? 0 : item.calories),
        0,
      );
      const extraCal = log.extras.reduce((s, e) => s + e.calories, 0);
      return eatenCal + extraCal;
    },
    [getMealLog],
  );

  const getAdjustedDayCal = useCallback(
    (dayIdx: number, dayPlan: DayPlan): number => {
      return MEAL_KEYS.reduce((total, key) => {
        const meal = dayPlan.meals[key];
        if (!meal) return total;
        return total + getAdjustedMealCal(dayIdx, key, meal);
      }, 0);
    },
    [getAdjustedMealCal],
  );

  const currentDay = plan[selectedDay];

  // ── Render states ──────────────────────────────────────────────────────

  if (screen === 'idle') {
    return (
      <View style={styles.root}>
        <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
          <Text style={styles.headerTitle}>Diyet Listesi</Text>
          <Text style={styles.headerSub}>AI destekli kisisel diyet plani</Text>
        </View>
        <View style={styles.idleWrap}>
          <Text style={styles.idleIcon}>🥗</Text>
          <Text style={styles.idleTitle}>Kisisel Diyet Planin</Text>
          <Text style={styles.idleDesc}>
            Yapay zeka destekli diyetisyenimiz sana ozel{'\n'}
            7 gunluk 6 ogunluk bir diyet listesi hazirlayacak.{'\n\n'}
            Birkaç soru soracagiz, sonra planin hazir!
          </Text>
          <Pressable style={styles.startBtn} onPress={startWizard}>
            <Text style={styles.startBtnText}>Diyet Listesi Olustur</Text>
          </Pressable>
          {plan.length > 0 && (
            <Pressable style={styles.viewOldBtn} onPress={() => setScreen('result')}>
              <Text style={styles.viewOldText}>Onceki plani gor</Text>
            </Pressable>
          )}
        </View>
      </View>
    );
  }

  if (screen === 'loading') {
    return (
      <View style={styles.root}>
        <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
          <Text style={styles.headerTitle}>Diyet Listesi</Text>
          <Text style={styles.headerSub}>Plan hazirlaniyor...</Text>
        </View>
        <View style={styles.loadingWrap}>
          <ActivityIndicator size="large" color="#16a34a" />
          <Text style={styles.loadingTitle}>Yapay zeka diyet listeni hazirlaniyor</Text>
          <Text style={styles.loadingDesc}>
            Bilgilerin degerlendirilip{'\n'}kisisel planin olusturuluyor...
          </Text>
        </View>
      </View>
    );
  }

  if (screen === 'wizard') {
    return (
      <View style={styles.root}>
        <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
          <Text style={styles.headerTitle}>Diyet Listesi</Text>
          <Text style={styles.headerSub}>Adim {step + 1} / {TOTAL_STEPS}</Text>
        </View>

        {/* Progress bar */}
        <View style={styles.progressBar}>
          <View style={[styles.progressFill, { width: `${((step + 1) / TOTAL_STEPS) * 100}%` }]} />
        </View>

        <ScrollView
          style={styles.wizardScroll}
          contentContainerStyle={styles.wizardContent}
          keyboardShouldPersistTaps="handled"
        >
          {step === 0 && (
            <WizardCard title="Fiziksel Bilgilerin" subtitle="Profil bilgilerin otomatik dolduruldu">
              <LabeledInput
                label="Yas"
                value={String(wizard.age)}
                onChangeText={(v) => setWizard((p) => ({ ...p, age: parseInt(v, 10) || 0 }))}
                keyboardType="numeric"
              />
              <Text style={styles.fieldLabel}>Cinsiyet</Text>
              <View style={styles.toggleRow}>
                {[{ id: 'male', label: 'Erkek' }, { id: 'female', label: 'Kadin' }].map((g) => (
                  <Pressable
                    key={g.id}
                    style={[styles.toggleBtn, wizard.gender === g.id && styles.toggleBtnActive]}
                    onPress={() => setWizard((p) => ({ ...p, gender: g.id }))}
                  >
                    <Text style={[styles.toggleText, wizard.gender === g.id && styles.toggleTextActive]}>
                      {g.label}
                    </Text>
                  </Pressable>
                ))}
              </View>
              <LabeledInput
                label="Boy (cm)"
                value={String(wizard.height_cm)}
                onChangeText={(v) => setWizard((p) => ({ ...p, height_cm: parseInt(v, 10) || 0 }))}
                keyboardType="numeric"
              />
              <LabeledInput
                label="Kilo (kg)"
                value={String(wizard.weight_kg)}
                onChangeText={(v) => setWizard((p) => ({ ...p, weight_kg: parseInt(v, 10) || 0 }))}
                keyboardType="numeric"
              />
            </WizardCard>
          )}

          {step === 1 && (
            <WizardCard title="Hedefin Ne?" subtitle="Diyet planin buna gore hazirlanacak">
              {GOAL_OPTIONS.map((g) => (
                <Pressable
                  key={g.id}
                  style={[styles.goalCard, wizard.goal === g.id && styles.goalCardActive]}
                  onPress={() => setWizard((p) => ({ ...p, goal: g.id }))}
                >
                  <Text style={styles.goalIcon}>{g.icon}</Text>
                  <Text style={[styles.goalLabel, wizard.goal === g.id && styles.goalLabelActive]}>
                    {g.label}
                  </Text>
                </Pressable>
              ))}
            </WizardCard>
          )}

          {step === 2 && (
            <WizardCard title="Alerjen Durumun" subtitle="Varsa alerjilerini sec (coklu secim)">
              {ALLERGEN_OPTIONS.map((a) => {
                const selected = wizard.allergens.includes(a.id);
                return (
                  <Pressable
                    key={a.id}
                    style={[styles.checkRow, selected && styles.checkRowActive]}
                    onPress={() => toggleArrayItem('allergens', a.id)}
                  >
                    <View style={[styles.checkbox, selected && styles.checkboxActive]}>
                      {selected && <Text style={styles.checkmark}>✓</Text>}
                    </View>
                    <Text style={[styles.checkLabel, selected && styles.checkLabelActive]}>
                      {a.label}
                    </Text>
                  </Pressable>
                );
              })}
              <Text style={styles.hintText}>Alerjen yoksa bu adimi gecebilirsin</Text>
            </WizardCard>
          )}

          {step === 3 && (
            <WizardCard title="Sevmedigin Yemekler" subtitle="Diyet listesinde bulunmasini istemedigin yemekler">
              <TextInput
                style={styles.multilineInput}
                value={wizard.disliked_foods}
                onChangeText={(v) => setWizard((p) => ({ ...p, disliked_foods: v }))}
                placeholder="Ornek: ciger, ispanak, patlican, brokoli..."
                placeholderTextColor="#9ca3af"
                multiline
                numberOfLines={4}
                textAlignVertical="top"
              />
              <Text style={styles.hintText}>Virgul ile ayirarak yaz. Yoksa bos birakabilirsin</Text>
            </WizardCard>
          )}

          {step === 4 && (
            <WizardCard title="Saglik Durumun" subtitle="Varsa mevcut saglik durumlarini sec">
              {HEALTH_OPTIONS.map((h) => {
                const selected = wizard.health_conditions.includes(h.id);
                return (
                  <Pressable
                    key={h.id}
                    style={[styles.checkRow, selected && styles.checkRowActive]}
                    onPress={() => toggleArrayItem('health_conditions', h.id)}
                  >
                    <View style={[styles.checkbox, selected && styles.checkboxActive]}>
                      {selected && <Text style={styles.checkmark}>✓</Text>}
                    </View>
                    <Text style={[styles.checkLabel, selected && styles.checkLabelActive]}>
                      {h.label}
                    </Text>
                  </Pressable>
                );
              })}
              <Text style={styles.hintText}>Saglik sorunu yoksa bu adimi gecebilirsin</Text>
            </WizardCard>
          )}

          {step === 5 && (
            <WizardCard title="Aktivite Seviyen" subtitle="Haftalik fiziksel aktivite durumun">
              {ACTIVITY_OPTIONS.map((a) => (
                <Pressable
                  key={a.id}
                  style={[styles.radioRow, wizard.activity_level === a.id && styles.radioRowActive]}
                  onPress={() => setWizard((p) => ({ ...p, activity_level: a.id }))}
                >
                  <View style={[styles.radioCircle, wizard.activity_level === a.id && styles.radioCircleActive]}>
                    {wizard.activity_level === a.id && <View style={styles.radioDot} />}
                  </View>
                  <Text style={[styles.radioLabel, wizard.activity_level === a.id && styles.radioLabelActive]}>
                    {a.label}
                  </Text>
                </Pressable>
              ))}
            </WizardCard>
          )}
        </ScrollView>

        {/* Bottom nav */}
        <View style={[styles.wizardNav, { paddingBottom: Math.max(insets.bottom, 12) }]}>
          <Pressable style={styles.backBtn} onPress={prevStep}>
            <Text style={styles.backBtnText}>{step === 0 ? 'Iptal' : 'Geri'}</Text>
          </Pressable>
          {step < TOTAL_STEPS - 1 ? (
            <Pressable style={styles.nextBtn} onPress={nextStep}>
              <Text style={styles.nextBtnText}>Devam</Text>
            </Pressable>
          ) : (
            <Pressable style={styles.submitBtn} onPress={submitPlan}>
              <Text style={styles.submitBtnText}>Planı Olustur</Text>
            </Pressable>
          )}
        </View>
      </View>
    );
  }

  // ── Result screen ──────────────────────────────────────────────────────

  const isToday = selectedDay === todayIndex;
  const isFutureDay = selectedDay > todayIndex;
  const adjustedDayCal = currentDay ? getAdjustedDayCal(selectedDay, currentDay) : 0;

  return (
    <View style={styles.root}>
      {/* Header */}
      <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
        <Text style={styles.headerTitle}>Diyet Listesi</Text>
        <Text style={styles.headerSub}>
          {isToday ? 'Bugunun Programi' : DAY_NAMES[selectedDay]}
          {' · '}{adjustedDayCal} kcal
        </Text>
      </View>

      {/* Day picker - always visible */}
      <View style={styles.dayPickerRow}>
        {DAY_NAMES.map((_name, idx) => (
          <Pressable
            key={idx}
            style={[
              styles.dayPickerItem,
              selectedDay === idx && styles.dayPickerItemActive,
              idx === todayIndex && selectedDay !== idx && styles.dayPickerItemToday,
            ]}
            onPress={() => setSelectedDay(idx)}
          >
            <Text style={[
              styles.dayPickerItemText,
              selectedDay === idx && styles.dayPickerItemTextActive,
            ]}>
              {DAY_SHORT[idx]}
            </Text>
            {idx === todayIndex && <View style={styles.todayDot} />}
          </Pressable>
        ))}
      </View>

      {currentDay && (
        <ScrollView style={styles.dayScroll} contentContainerStyle={styles.dayContent}>
          {/* Summary pills */}
          <View style={styles.summaryRow}>
            <SummaryPill label="Plan" value={`${currentDay.total_calories}`} color="#9ca3af" />
            <SummaryPill label="Gercek" value={`${adjustedDayCal}`} color="#16a34a" />
            <SummaryPill
              label="Fark"
              value={`${adjustedDayCal - currentDay.total_calories > 0 ? '+' : ''}${adjustedDayCal - currentDay.total_calories}`}
              color={adjustedDayCal > currentDay.total_calories ? '#ef4444' : '#3b82f6'}
            />
          </View>

          {/* Day note */}
          {currentDay.note ? (
            <View style={styles.dayNoteCard}>
              <Text style={styles.dayNoteText}>{currentDay.note}</Text>
            </View>
          ) : null}

          {/* Meals */}
          {MEAL_KEYS.map((mealKey) => {
            const meal = currentDay.meals[mealKey];
            if (!meal) return null;
            const log = getMealLog(selectedDay, mealKey);
            const adjCal = getAdjustedMealCal(selectedDay, mealKey, meal);
            const isCompleted = !!completions[selectedDay]?.[mealKey];
            const hasChanges = log.skippedIndices.length > 0 || log.extras.length > 0;
            return (
              <View
                key={mealKey}
                style={[
                  styles.mealCard,
                  isCompleted && !hasChanges && styles.mealCardCompleted,
                  hasChanges && styles.mealCardEdited,
                ]}
              >
                <View style={styles.mealHeader}>
                  <Text style={styles.mealIcon}>{MEAL_ICONS[mealKey]}</Text>
                  <Text style={styles.mealLabel}>{MEAL_LABELS[mealKey]}</Text>
                  <View style={{ flex: 1 }} />
                  {isCompleted && !hasChanges && (
                    <View style={[styles.mealBadge, styles.mealBadgeComplete]}>
                      <Text style={styles.mealBadgeCompleteText}>Tamamlandi</Text>
                    </View>
                  )}
                  {hasChanges && (
                    <View style={[styles.mealBadge, styles.mealBadgeEdit]}>
                      <Text style={styles.mealBadgeText}>Duzenlendi</Text>
                    </View>
                  )}
                </View>
                {meal.items.map((item, idx) => {
                  const skipped = log.skippedIndices.includes(idx);
                  return (
                    <View key={idx} style={styles.itemRow}>
                      <Text style={[styles.itemName, skipped && styles.mealTextStrike]}>
                        {item.name}
                      </Text>
                      <Text style={[styles.itemMeta, skipped && styles.mealTextStrike]}>
                        {item.grams}g · {item.calories} kcal
                      </Text>
                    </View>
                  );
                })}
                {log.extras.length > 0 && (
                  <View style={styles.extrasPreview}>
                    {log.extras.map((e) => (
                      <Text key={e.id} style={styles.extraPreviewText}>
                        + {e.name} ({e.grams}g) — {e.calories} kcal
                      </Text>
                    ))}
                  </View>
                )}
                <View style={styles.mealMacros}>
                  <MacroPill label="Plan" value={`${meal.total_calories}`} unit="kcal" color="#9ca3af" />
                  <MacroPill
                    label="Gercek"
                    value={`${adjCal}`}
                    unit="kcal"
                    color={adjCal !== meal.total_calories ? '#ef4444' : '#16a34a'}
                  />
                </View>
                {/* Action buttons */}
                <View style={styles.mealActions}>
                  {!isCompleted ? (
                    <Pressable
                      style={[styles.completeBtn, isFutureDay && styles.completeBtnDisabled]}
                      onPress={() => !isFutureDay && markMealComplete(selectedDay, mealKey)}
                      disabled={isFutureDay}
                    >
                      <Text style={[styles.completeBtnText, isFutureDay && { opacity: 0.6 }]}>
                        {isFutureDay ? 'Henuz gelmedi' : 'Tamamlandi'}
                      </Text>
                    </Pressable>
                  ) : (
                    <View style={styles.completedIndicator}>
                      <Text style={styles.completedText}>✓ Tamamlandi</Text>
                    </View>
                  )}
                  <Pressable
                    style={styles.editBtn}
                    onPress={() => setEditingMeal({ day: selectedDay, key: mealKey })}
                  >
                    <Text style={styles.editBtnText}>Duzenle</Text>
                  </Pressable>
                </View>
              </View>
            );
          })}

          {/* Actions */}
          <Pressable style={styles.newPlanBtn} onPress={startWizard}>
            <Text style={styles.newPlanBtnText}>Yeni Plan Olustur</Text>
          </Pressable>

          {!isToday && (
            <Pressable
              style={styles.goTodayBtn}
              onPress={() => setSelectedDay(todayIndex)}
            >
              <Text style={styles.goTodayText}>Bugune Don</Text>
            </Pressable>
          )}

          <View style={{ height: 40 }} />
        </ScrollView>
      )}

      {/* Meal edit modal */}
      {editingMeal && (
        <MealEditModal
          meal={plan[editingMeal.day]?.meals[editingMeal.key]}
          mealLabel={MEAL_LABELS[editingMeal.key]}
          mealIcon={MEAL_ICONS[editingMeal.key]}
          log={getMealLog(editingMeal.day, editingMeal.key)}
          onSave={(log) => {
            setMealLog(editingMeal.day, editingMeal.key, log);
            setEditingMeal(null);
          }}
          onClose={() => setEditingMeal(null)}
        />
      )}
    </View>
  );
}

// ── Meal Edit Modal ─────────────────────────────────────────────────────────

function MealEditModal({
  meal,
  mealLabel,
  mealIcon,
  log,
  onSave,
  onClose,
}: {
  meal: MealData | undefined;
  mealLabel: string;
  mealIcon: string;
  log: MealLog;
  onSave: (log: MealLog) => void;
  onClose: () => void;
}) {
  const insets = useSafeAreaInsets();
  const [skipped, setSkipped] = useState<Set<number>>(new Set(log.skippedIndices));
  const [extras, setExtras] = useState<ExtraFood[]>(log.extras);
  const [newName, setNewName] = useState('');
  const [newGrams, setNewGrams] = useState('');
  const [estimating, setEstimating] = useState(false);
  const [calorieEdit, setCalorieEdit] = useState<{ id: string; name: string; draft: string } | null>(null);

  const dragToClose = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => false,
      onMoveShouldSetPanResponder: (_e, g) => g.dy > 10 && g.dy > Math.abs(g.dx),
      onPanResponderRelease: (_e, g) => {
        if (g.dy > 50) onClose();
      },
    }),
  ).current;

  if (!meal) return null;

  const toggleSkip = (idx: number) => {
    setSkipped((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const eatenCal = meal.items.reduce(
    (s, item, idx) => s + (skipped.has(idx) ? 0 : item.calories),
    0,
  );
  const skippedCal = meal.total_calories - eatenCal;
  const extraTotal = extras.reduce((s, e) => s + e.calories, 0);
  const actualCal = eatenCal + extraTotal;

  const addExtra = async () => {
    const name = newName.trim();
    const grams = parseInt(newGrams, 10) || 0;
    if (!name || grams <= 0) return;

    const id = Date.now().toString();
    setExtras((prev) => [...prev, { id, name, grams, calories: 0, loading: true }]);
    setNewName('');
    setNewGrams('');
    setEstimating(true);

    try {
      const res = await fetch(`${API_BASE_URL}/estimate-calories`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ food_name: name, grams }),
      });
      const data = await res.json();
      const cal = data.calories ?? 0;
      setExtras((prev) => prev.map((e) => (e.id === id ? { ...e, calories: cal, loading: false } : e)));
      if (cal === 0) {
        Alert.alert('Uyari', `"${name}" icin kalori bilgisi bulunamadi. Manuel girebilirsiniz.`);
      }
    } catch {
      setExtras((prev) => prev.map((e) => (e.id === id ? { ...e, calories: 0, loading: false } : e)));
    } finally {
      setEstimating(false);
    }
  };

  const removeExtra = (id: string) => {
    setExtras((prev) => prev.filter((e) => e.id !== id));
  };

  const handleSave = () => {
    onSave({
      skippedIndices: Array.from(skipped),
      extras: extras.filter((e) => !e.loading),
    });
  };

  return (
    <Modal
      visible
      animationType="slide"
      transparent
      onRequestClose={onClose}
    >
      {calorieEdit && (
        <Modal
          visible
          transparent
          animationType="fade"
          onRequestClose={() => setCalorieEdit(null)}
        >
          <KeyboardAvoidingView
            style={ms.calKav}
            behavior={Platform.OS === 'ios' ? 'padding' : undefined}
          >
            <Pressable
              style={[StyleSheet.absoluteFillObject, { backgroundColor: 'rgba(0,0,0,0.5)' }]}
              onPress={() => setCalorieEdit(null)}
            />
            <View style={ms.calSheet} pointerEvents="box-none">
              <Text style={ms.calTitle}>Kalori duzenle</Text>
              <Text style={ms.calSub}>{calorieEdit.name}</Text>
              <Text style={ms.calFieldLabel}>Kalori (kcal)</Text>
              <TextInput
                style={ms.calInput}
                value={calorieEdit.draft}
                onChangeText={(v) => setCalorieEdit((c) => (c ? { ...c, draft: v } : null))}
                keyboardType="number-pad"
                placeholder="0"
                placeholderTextColor="#9ca3af"
                autoFocus
              />
              <View style={ms.calActions}>
                <Pressable
                  style={ms.calCancelBtn}
                  onPress={() => setCalorieEdit(null)}
                >
                  <Text style={ms.calCancelText}>Iptal</Text>
                </Pressable>
                <Pressable
                  style={ms.calSaveBtn}
                  onPress={() => {
                    const cal = parseInt(calorieEdit.draft, 10);
                    if (Number.isNaN(cal) || cal < 0) {
                      return;
                    }
                    setExtras((prev) =>
                      prev.map((x) => (x.id === calorieEdit.id ? { ...x, calories: cal } : x)),
                    );
                    setCalorieEdit(null);
                  }}
                >
                  <Text style={ms.calSaveText}>Kaydet</Text>
                </Pressable>
              </View>
            </View>
          </KeyboardAvoidingView>
        </Modal>
      )}
      <View style={ms.overlay}>
        <Pressable
          style={[StyleSheet.absoluteFillObject, { backgroundColor: 'rgba(0,0,0,0.45)' }]}
          onPress={onClose}
        />
        <KeyboardAvoidingView
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
          style={ms.kaWrap}
          pointerEvents="box-none"
        >
          <View style={[ms.sheet, { paddingBottom: Math.max(insets.bottom, 16) }]}>
            <View {...dragToClose.panHandlers} style={ms.dragHeaderBlock}>
              <View style={ms.dragPill} />
              <View style={ms.header}>
                <Text style={ms.headerIcon}>{mealIcon}</Text>
                <Text style={ms.headerTitle}>{mealLabel}</Text>
                <Pressable onPress={onClose} hitSlop={12}>
                  <Text style={ms.closeBtn}>✕</Text>
                </Pressable>
              </View>
            </View>

            <ScrollView style={ms.body} keyboardShouldPersistTaps="handled">
              {/* Planned items with checkboxes */}
              <View style={ms.section}>
                <Text style={ms.sectionTitle}>Planlanan Yemekler</Text>
                <Text style={ms.hint}>Yemedigin yiyeceklerin isaretini kaldir</Text>
                {meal.items.map((item, idx) => {
                  const isSkipped = skipped.has(idx);
                  return (
                    <Pressable
                      key={idx}
                      style={[ms.itemCheckRow, isSkipped && ms.itemCheckRowSkipped]}
                      onPress={() => toggleSkip(idx)}
                    >
                      <View style={[ms.toggleBox, !isSkipped && ms.toggleBoxActive]}>
                        {!isSkipped && <Text style={ms.toggleCheck}>✓</Text>}
                      </View>
                      <View style={ms.itemInfo}>
                        <Text style={[ms.itemName, isSkipped && ms.itemNameStrike]}>
                          {item.name}
                        </Text>
                        <Text style={ms.itemDetail}>
                          {item.grams}g · {item.calories} kcal
                        </Text>
                      </View>
                    </Pressable>
                  );
                })}
              </View>

              {/* Extras */}
              <View style={ms.section}>
                <Text style={ms.sectionTitle}>Ekstra Yediklerim</Text>
                <Text style={ms.hint}>Yemek adini ve gramini gir, kalori otomatik hesaplanir</Text>

                {extras.map((e) => (
                  <View key={e.id} style={ms.extraRow}>
                    <View style={ms.extraInfo}>
                      <Text style={ms.extraName}>{e.name}</Text>
                      <Text style={ms.extraGrams}>{e.grams}g</Text>
                    </View>
                    {e.loading ? (
                      <ActivityIndicator size="small" color="#16a34a" style={{ marginRight: 10 }} />
                    ) : (
                      <Pressable
                        style={ms.extraCalWrap}
                        onPress={() => setCalorieEdit({ id: e.id, name: e.name, draft: String(e.calories) })}
                      >
                        <Text style={ms.extraCal}>{e.calories} kcal</Text>
                        <Text style={ms.extraEditHint}>duzenle</Text>
                      </Pressable>
                    )}
                    <Pressable onPress={() => removeExtra(e.id)} hitSlop={8}>
                      <Text style={ms.extraDel}>✕</Text>
                    </Pressable>
                  </View>
                ))}

                <View style={ms.addRow}>
                  <TextInput
                    style={[ms.input, { flex: 3 }]}
                    value={newName}
                    onChangeText={setNewName}
                    placeholder="Yiyecek adi (bal, ekmek...)"
                    placeholderTextColor="#9ca3af"
                  />
                  <TextInput
                    style={[ms.input, { flex: 1, marginLeft: 8 }]}
                    value={newGrams}
                    onChangeText={setNewGrams}
                    placeholder="gram"
                    placeholderTextColor="#9ca3af"
                    keyboardType="numeric"
                  />
                  <Pressable
                    style={[ms.addBtn, estimating && { opacity: 0.5 }]}
                    onPress={addExtra}
                    disabled={estimating}
                  >
                    <Text style={ms.addBtnText}>+</Text>
                  </Pressable>
                </View>
              </View>

              {/* Summary */}
              <View style={ms.summaryBox}>
                <View style={ms.summaryLine}>
                  <Text style={ms.summaryLabel}>Plan kalori</Text>
                  <Text style={ms.summaryVal}>{meal.total_calories} kcal</Text>
                </View>
                {skippedCal > 0 && (
                  <View style={ms.summaryLine}>
                    <Text style={ms.summaryLabel}>Yemediklerim</Text>
                    <Text style={[ms.summaryVal, { color: '#3b82f6' }]}>-{skippedCal} kcal</Text>
                  </View>
                )}
                {extraTotal > 0 && (
                  <View style={ms.summaryLine}>
                    <Text style={ms.summaryLabel}>Ekstralar</Text>
                    <Text style={[ms.summaryVal, { color: '#ef4444' }]}>+{extraTotal} kcal</Text>
                  </View>
                )}
                <View style={[ms.summaryLine, ms.summaryTotal]}>
                  <Text style={ms.summaryTotalLabel}>Gercek Kalori</Text>
                  <Text style={ms.summaryTotalVal}>{actualCal} kcal</Text>
                </View>
              </View>
            </ScrollView>

            <Pressable style={ms.saveBtn} onPress={handleSave}>
              <Text style={ms.saveBtnText}>Kaydet</Text>
            </Pressable>
          </View>
        </KeyboardAvoidingView>
      </View>
    </Modal>
  );
}

// ── Sub-components ───────────────────────────────────────────────────────────

function WizardCard({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <View style={styles.wizardCard}>
      <Text style={styles.wizardCardTitle}>{title}</Text>
      <Text style={styles.wizardCardSub}>{subtitle}</Text>
      {children}
    </View>
  );
}

function LabeledInput({
  label, value, onChangeText, keyboardType,
}: {
  label: string; value: string; onChangeText: (v: string) => void; keyboardType?: 'numeric' | 'default';
}) {
  return (
    <>
      <Text style={styles.fieldLabel}>{label}</Text>
      <TextInput
        style={styles.fieldInput}
        value={value}
        onChangeText={onChangeText}
        keyboardType={keyboardType}
        placeholderTextColor="#9ca3af"
      />
    </>
  );
}

function SummaryPill({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <View style={styles.summaryPill}>
      <Text style={styles.summaryPillLabel}>{label}</Text>
      <Text style={[styles.summaryPillValue, { color }]}>{value}</Text>
    </View>
  );
}

function MacroPill({ label, value, unit, color }: { label: string; value: string; unit: string; color: string }) {
  return (
    <View style={styles.macroPill}>
      <Text style={[styles.macroPillValue, { color }]}>{value}</Text>
      <Text style={styles.macroPillUnit}>{unit}</Text>
    </View>
  );
}

// ── Styles ───────────────────────────────────────────────────────────────────

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#f8faf8' },

  header: { backgroundColor: '#16a34a', paddingHorizontal: 20, paddingBottom: 14 },
  headerTitle: { color: '#fff', fontSize: 22, fontWeight: '700' },
  headerSub: { color: 'rgba(255,255,255,0.8)', fontSize: 13, marginTop: 2 },

  // Idle
  idleWrap: { flex: 1, justifyContent: 'center', alignItems: 'center', paddingHorizontal: 32 },
  idleIcon: { fontSize: 64, marginBottom: 16 },
  idleTitle: { fontSize: 24, fontWeight: '800', color: '#1f2937', marginBottom: 12 },
  idleDesc: { fontSize: 14, color: '#6b7280', textAlign: 'center', lineHeight: 22, marginBottom: 32 },
  startBtn: {
    backgroundColor: '#16a34a',
    paddingHorizontal: 36,
    paddingVertical: 16,
    borderRadius: 16,
    minWidth: 220,
    alignItems: 'center',
  },
  startBtnText: { color: '#fff', fontSize: 17, fontWeight: '700' },
  viewOldBtn: { marginTop: 16 },
  viewOldText: { color: '#16a34a', fontSize: 14, fontWeight: '600' },

  // Loading
  loadingWrap: { flex: 1, justifyContent: 'center', alignItems: 'center', paddingHorizontal: 40 },
  loadingTitle: { fontSize: 18, fontWeight: '700', color: '#1f2937', marginTop: 24, textAlign: 'center' },
  loadingDesc: { fontSize: 14, color: '#6b7280', marginTop: 8, textAlign: 'center', lineHeight: 22 },

  // Progress bar
  progressBar: { height: 4, backgroundColor: '#e5e7eb' },
  progressFill: { height: 4, backgroundColor: '#16a34a', borderRadius: 2 },

  // Wizard
  wizardScroll: { flex: 1 },
  wizardContent: { padding: 16 },
  wizardCard: {
    backgroundColor: '#fff',
    borderRadius: 20,
    padding: 22,
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  wizardCardTitle: { fontSize: 22, fontWeight: '800', color: '#1f2937', marginBottom: 4 },
  wizardCardSub: { fontSize: 13, color: '#9ca3af', marginBottom: 20 },

  fieldLabel: { fontSize: 13, fontWeight: '600', color: '#6b7280', marginBottom: 6, marginTop: 14 },
  fieldInput: {
    backgroundColor: '#f3f4f6',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 16,
    color: '#1f2937',
  },

  toggleRow: { flexDirection: 'row', gap: 10 },
  toggleBtn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 12,
    backgroundColor: '#f3f4f6',
    alignItems: 'center',
  },
  toggleBtnActive: { backgroundColor: '#16a34a' },
  toggleText: { fontSize: 15, fontWeight: '600', color: '#6b7280' },
  toggleTextActive: { color: '#fff' },

  goalCard: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 16,
    paddingHorizontal: 18,
    borderRadius: 14,
    backgroundColor: '#f9fafb',
    marginBottom: 10,
    borderWidth: 2,
    borderColor: 'transparent',
  },
  goalCardActive: { borderColor: '#16a34a', backgroundColor: '#f0fdf4' },
  goalIcon: { fontSize: 28, marginRight: 14 },
  goalLabel: { fontSize: 16, fontWeight: '600', color: '#4b5563' },
  goalLabelActive: { color: '#15803d' },

  checkRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 14,
    paddingHorizontal: 14,
    borderRadius: 12,
    backgroundColor: '#f9fafb',
    marginBottom: 8,
  },
  checkRowActive: { backgroundColor: '#fef2f2' },
  checkbox: {
    width: 24,
    height: 24,
    borderRadius: 6,
    borderWidth: 2,
    borderColor: '#d1d5db',
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  checkboxActive: { backgroundColor: '#ef4444', borderColor: '#ef4444' },
  checkmark: { color: '#fff', fontSize: 14, fontWeight: '800' },
  checkLabel: { fontSize: 15, color: '#4b5563', flex: 1 },
  checkLabelActive: { color: '#991b1b', fontWeight: '600' },
  hintText: { fontSize: 12, color: '#9ca3af', marginTop: 12, fontStyle: 'italic' },

  multilineInput: {
    backgroundColor: '#f3f4f6',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 15,
    color: '#1f2937',
    minHeight: 100,
  },

  radioRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 14,
    paddingHorizontal: 14,
    borderRadius: 12,
    marginBottom: 8,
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

  // Wizard nav
  wizardNav: {
    flexDirection: 'row',
    paddingHorizontal: 16,
    paddingTop: 12,
    gap: 10,
    backgroundColor: '#fff',
    borderTopWidth: 1,
    borderTopColor: '#e5e7eb',
  },
  backBtn: {
    flex: 1,
    paddingVertical: 14,
    borderRadius: 14,
    backgroundColor: '#f3f4f6',
    alignItems: 'center',
  },
  backBtnText: { fontSize: 15, fontWeight: '600', color: '#6b7280' },
  nextBtn: {
    flex: 2,
    paddingVertical: 14,
    borderRadius: 14,
    backgroundColor: '#16a34a',
    alignItems: 'center',
  },
  nextBtnText: { fontSize: 15, fontWeight: '700', color: '#fff' },
  submitBtn: {
    flex: 2,
    paddingVertical: 14,
    borderRadius: 14,
    backgroundColor: '#2563eb',
    alignItems: 'center',
  },
  submitBtnText: { fontSize: 15, fontWeight: '700', color: '#fff' },

  // Day picker dropdown
  dayPickerRow: {
    flexDirection: 'row',
    backgroundColor: '#fff',
    paddingHorizontal: 10,
    paddingVertical: 8,
    gap: 4,
    borderBottomWidth: 1,
    borderBottomColor: '#e5e7eb',
  },
  dayPickerItem: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 8,
    borderRadius: 10,
    backgroundColor: '#f9fafb',
  },
  dayPickerItemActive: { backgroundColor: '#16a34a' },
  dayPickerItemToday: { borderWidth: 1.5, borderColor: '#16a34a' },
  dayPickerItemText: { fontSize: 12, fontWeight: '700', color: '#4b5563' },
  dayPickerItemTextActive: { color: '#fff' },
  todayDot: {
    width: 5,
    height: 5,
    borderRadius: 3,
    backgroundColor: '#16a34a',
    marginTop: 3,
  },

  // Result - day content
  dayScroll: { flex: 1 },
  dayContent: { padding: 16 },

  summaryRow: { flexDirection: 'row', gap: 10, marginBottom: 16 },
  summaryPill: {
    flex: 1,
    backgroundColor: '#fff',
    borderRadius: 12,
    padding: 12,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  summaryPillLabel: { fontSize: 11, color: '#9ca3af', marginBottom: 4 },
  summaryPillValue: { fontSize: 15, fontWeight: '700' },

  // Day note
  dayNoteCard: {
    backgroundColor: '#f0fdf4',
    borderRadius: 12,
    paddingHorizontal: 16,
    paddingVertical: 10,
    marginBottom: 16,
    borderLeftWidth: 3,
    borderLeftColor: '#16a34a',
  },
  dayNoteText: { fontSize: 13, color: '#374151', fontStyle: 'italic', lineHeight: 19 },

  // Meal card
  mealCard: {
    backgroundColor: '#fff',
    borderRadius: 16,
    padding: 18,
    marginBottom: 12,
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  mealCardCompleted: { borderColor: '#16a34a', backgroundColor: '#f0fdf4' },
  mealCardEdited: { borderColor: '#fbbf24' },
  mealHeader: { flexDirection: 'row', alignItems: 'center', marginBottom: 8 },
  mealIcon: { fontSize: 18, marginRight: 8 },
  mealLabel: {
    fontSize: 12,
    fontWeight: '700',
    color: '#16a34a',
    textTransform: 'uppercase',
    letterSpacing: 0.5,
  },
  mealBadge: { borderRadius: 6, paddingHorizontal: 8, paddingVertical: 2 },
  mealBadgeComplete: { backgroundColor: '#dcfce7' },
  mealBadgeCompleteText: { fontSize: 10, fontWeight: '700', color: '#15803d' },
  mealBadgeEdit: { backgroundColor: '#fef9c3' },
  mealBadgeText: { fontSize: 10, fontWeight: '700', color: '#92400e' },
  mealTextStrike: { textDecorationLine: 'line-through', color: '#9ca3af' },
  itemRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 4,
  },
  itemName: { fontSize: 14, fontWeight: '600', color: '#374151', flex: 1 },
  itemMeta: { fontSize: 12, color: '#6b7280', marginLeft: 8 },
  extrasPreview: { marginTop: 6, marginBottom: 6 },
  extraPreviewText: { fontSize: 12, color: '#16a34a', fontWeight: '600', marginBottom: 2 },
  mealMacros: { flexDirection: 'row', gap: 8, marginTop: 10 },
  macroPill: {
    flex: 1,
    backgroundColor: '#f9fafb',
    borderRadius: 10,
    paddingVertical: 8,
    alignItems: 'center',
  },
  macroPillValue: { fontSize: 15, fontWeight: '700' },
  macroPillUnit: { fontSize: 10, color: '#9ca3af', marginTop: 1 },

  // Meal action buttons
  mealActions: { flexDirection: 'row', gap: 10, marginTop: 12 },
  completeBtn: {
    flex: 1,
    backgroundColor: '#16a34a',
    paddingVertical: 10,
    borderRadius: 10,
    alignItems: 'center',
  },
  completeBtnDisabled: { backgroundColor: '#9ca3af' },
  completeBtnText: { color: '#fff', fontSize: 13, fontWeight: '700' },
  completedIndicator: {
    flex: 1,
    backgroundColor: '#dcfce7',
    paddingVertical: 10,
    borderRadius: 10,
    alignItems: 'center',
  },
  completedText: { color: '#15803d', fontSize: 13, fontWeight: '700' },
  editBtn: {
    flex: 1,
    backgroundColor: '#f3f4f6',
    paddingVertical: 10,
    borderRadius: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  editBtnText: { color: '#374151', fontSize: 13, fontWeight: '700' },

  // New plan
  newPlanBtn: {
    borderWidth: 2,
    borderColor: '#16a34a',
    borderRadius: 14,
    paddingVertical: 14,
    alignItems: 'center',
    marginTop: 8,
  },
  newPlanBtnText: { color: '#16a34a', fontSize: 15, fontWeight: '700' },
  goTodayBtn: {
    paddingVertical: 12,
    alignItems: 'center',
    marginTop: 8,
  },
  goTodayText: { color: '#16a34a', fontSize: 14, fontWeight: '600' },
});

// ── Modal styles ──────────────────────────────────────────────────────────────

const ms = StyleSheet.create({
  overlay: { flex: 1 },
  kaWrap: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'flex-end',
  },
  sheet: {
    backgroundColor: '#fff',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    maxHeight: '88%',
  },
  dragHeaderBlock: {
    paddingTop: 6,
    borderBottomWidth: 1,
    borderBottomColor: '#f3f4f6',
  },
  dragPill: {
    width: 40,
    height: 4,
    borderRadius: 2,
    backgroundColor: '#d1d5db',
    alignSelf: 'center',
    marginBottom: 6,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingBottom: 12,
  },
  calKav: { flex: 1, justifyContent: 'center' },
  calSheet: {
    marginHorizontal: 24,
    backgroundColor: '#fff',
    borderRadius: 16,
    padding: 20,
    zIndex: 1,
  },
  calTitle: { fontSize: 18, fontWeight: '700', color: '#1f2937' },
  calSub: { fontSize: 14, color: '#6b7280', marginTop: 4, marginBottom: 12 },
  calFieldLabel: { fontSize: 12, fontWeight: '600', color: '#6b7280', marginBottom: 6 },
  calInput: {
    backgroundColor: '#f3f4f6',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 18,
    fontWeight: '600',
    color: '#1f2937',
    marginBottom: 16,
  },
  calActions: { flexDirection: 'row', gap: 10 },
  calCancelBtn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 12,
    backgroundColor: '#f3f4f6',
    alignItems: 'center',
  },
  calCancelText: { fontSize: 15, fontWeight: '600', color: '#6b7280' },
  calSaveBtn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 12,
    backgroundColor: '#16a34a',
    alignItems: 'center',
  },
  calSaveText: { fontSize: 15, fontWeight: '700', color: '#fff' },
  headerIcon: { fontSize: 22, marginRight: 8 },
  headerTitle: { fontSize: 18, fontWeight: '700', color: '#1f2937', flex: 1 },
  closeBtn: { fontSize: 20, color: '#9ca3af', fontWeight: '600' },
  body: { paddingHorizontal: 20 },
  section: { marginTop: 20 },
  sectionTitle: { fontSize: 15, fontWeight: '700', color: '#1f2937', marginBottom: 4 },
  hint: { fontSize: 12, color: '#9ca3af', marginBottom: 8 },
  itemCheckRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderRadius: 10,
    backgroundColor: '#f0fdf4',
    marginBottom: 6,
  },
  itemCheckRowSkipped: { backgroundColor: '#fef2f2' },
  itemInfo: { flex: 1, marginLeft: 12 },
  itemName: { fontSize: 14, fontWeight: '600', color: '#374151' },
  itemNameStrike: { textDecorationLine: 'line-through', color: '#9ca3af' },
  itemDetail: { fontSize: 12, color: '#6b7280', marginTop: 2 },
  toggleBox: {
    width: 26,
    height: 26,
    borderRadius: 7,
    borderWidth: 2,
    borderColor: '#d1d5db',
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 12,
  },
  toggleBoxActive: { backgroundColor: '#16a34a', borderColor: '#16a34a' },
  toggleCheck: { color: '#fff', fontSize: 15, fontWeight: '800' },
  toggleLabel: { fontSize: 15, fontWeight: '600', color: '#374151' },
  input: {
    backgroundColor: '#f3f4f6',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 14,
    color: '#1f2937',
    marginBottom: 8,
  },
  extraRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#f0fdf4',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    marginBottom: 6,
  },
  extraInfo: { flex: 1 },
  extraName: { fontSize: 14, fontWeight: '600', color: '#374151' },
  extraGrams: { fontSize: 11, color: '#6b7280', marginTop: 1 },
  extraCalWrap: { alignItems: 'flex-end', marginRight: 6, minWidth: 56 },
  extraCal: { fontSize: 13, color: '#16a34a', fontWeight: '700' },
  extraEditHint: { fontSize: 10, color: '#6b7280' },
  extraDel: { fontSize: 16, color: '#ef4444', fontWeight: '700' },
  addRow: { flexDirection: 'row', alignItems: 'flex-start' },
  addBtn: {
    width: 40,
    height: 40,
    borderRadius: 10,
    backgroundColor: '#16a34a',
    alignItems: 'center',
    justifyContent: 'center',
    marginLeft: 8,
  },
  addBtnText: { color: '#fff', fontSize: 22, fontWeight: '700' },
  summaryBox: {
    marginTop: 20,
    backgroundColor: '#f9fafb',
    borderRadius: 14,
    padding: 16,
    marginBottom: 16,
  },
  summaryLine: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 6,
  },
  summaryLabel: { fontSize: 13, color: '#6b7280' },
  summaryVal: { fontSize: 13, fontWeight: '600', color: '#374151' },
  summaryTotal: {
    borderTopWidth: 1,
    borderTopColor: '#e5e7eb',
    paddingTop: 10,
    marginTop: 6,
    marginBottom: 0,
  },
  summaryTotalLabel: { fontSize: 15, fontWeight: '700', color: '#1f2937' },
  summaryTotalVal: { fontSize: 15, fontWeight: '800', color: '#16a34a' },
  saveBtn: {
    marginHorizontal: 20,
    marginTop: 8,
    backgroundColor: '#16a34a',
    paddingVertical: 14,
    borderRadius: 14,
    alignItems: 'center',
  },
  saveBtnText: { color: '#fff', fontSize: 16, fontWeight: '700' },
});
