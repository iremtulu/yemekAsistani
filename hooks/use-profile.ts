import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useState } from 'react';

import { PROFILE_KEY } from '@/constants/storage-keys';

export type Gender = 'male' | 'female';
export type ActivityLevel = 'sedentary' | 'light' | 'moderate' | 'active' | 'very_active';
export type DietPreference = 'normal' | 'vegetarian' | 'gluten_free' | 'low_carb';
export type DietGoal = 'lose' | 'maintain' | 'gain';

export interface UserProfile {
  name: string;
  age: number;
  gender: Gender;
  height_cm: number;
  weight_kg: number;
  activity_level: ActivityLevel;
  diet_preference: DietPreference;
  diet_goal: DietGoal;
  daily_calorie_target: number;
}

const ACTIVITY_MULTIPLIERS: Record<ActivityLevel, number> = {
  sedentary: 1.2,
  light: 1.375,
  moderate: 1.55,
  active: 1.725,
  very_active: 1.9,
};

export const ACTIVITY_LABELS: Record<ActivityLevel, string> = {
  sedentary: 'Hareketsiz (masa basi)',
  light: 'Hafif aktif (haftada 1-3 gun)',
  moderate: 'Orta aktif (haftada 3-5 gun)',
  active: 'Aktif (haftada 6-7 gun)',
  very_active: 'Cok aktif (gunluk yogun spor)',
};

export const DIET_LABELS: Record<DietPreference, string> = {
  normal: 'Normal',
  vegetarian: 'Vejetaryen',
  gluten_free: 'Glutensiz',
  low_carb: 'Dusuk Karbonhidrat',
};

export const GOAL_LABELS: Record<DietGoal, string> = {
  lose: 'Kilo Vermek',
  maintain: 'Kiloyu Korumak',
  gain: 'Kilo Almak',
};

export const DEFAULT_PROFILE: UserProfile = {
  name: '',
  age: 25,
  gender: 'male',
  height_cm: 170,
  weight_kg: 70,
  activity_level: 'moderate',
  diet_preference: 'normal',
  diet_goal: 'lose',
  daily_calorie_target: 2200,
};

/** Mifflin-St Jeor BMR */
export function calculateBMR(gender: Gender, weight_kg: number, height_cm: number, age: number): number {
  if (gender === 'male') {
    return 10 * weight_kg + 6.25 * height_cm - 5 * age + 5;
  }
  return 10 * weight_kg + 6.25 * height_cm - 5 * age - 161;
}

export function calculateDailyCalories(
  gender: Gender,
  weight_kg: number,
  height_cm: number,
  age: number,
  activity: ActivityLevel,
): number {
  const bmr = calculateBMR(gender, weight_kg, height_cm, age);
  return Math.round(bmr * ACTIVITY_MULTIPLIERS[activity]);
}

export function useProfile() {
  const [profile, setProfile] = useState<UserProfile>(DEFAULT_PROFILE);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    AsyncStorage.getItem(PROFILE_KEY).then((raw) => {
      if (raw) {
        try {
          setProfile({ ...DEFAULT_PROFILE, ...JSON.parse(raw) });
        } catch { /* corrupted data — keep defaults */ }
      }
      setLoaded(true);
    });
  }, []);

  const saveProfile = useCallback(async (updated: UserProfile) => {
    setProfile(updated);
    await AsyncStorage.setItem(PROFILE_KEY, JSON.stringify(updated));
  }, []);

  const updateField = useCallback(
    <K extends keyof UserProfile>(key: K, value: UserProfile[K]) => {
      setProfile((prev) => ({ ...prev, [key]: value }));
    },
    [],
  );

  const recalculate = useCallback(
    (p: UserProfile): UserProfile => ({
      ...p,
      daily_calorie_target: calculateDailyCalories(
        p.gender,
        p.weight_kg,
        p.height_cm,
        p.age,
        p.activity_level,
      ),
    }),
    [],
  );

  return { profile, loaded, saveProfile, updateField, recalculate };
}
