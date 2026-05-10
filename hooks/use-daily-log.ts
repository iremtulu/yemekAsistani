import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useState } from 'react';

import { DAILY_LOG_KEY } from '@/constants/storage-keys';

export interface FoodEntry {
  id: string;
  dish_id: string;
  dish_name: string;
  portion: number;
  calories: number;
  protein: number;
  fat: number;
  carb: number;
  timestamp: number;
}

export interface DayLog {
  date: string;
  entries: FoodEntry[];
}

function todayKey(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

function uid(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

async function loadAllLogs(): Promise<Record<string, DayLog>> {
  const raw = await AsyncStorage.getItem(DAILY_LOG_KEY);
  if (!raw) return {};
  try {
    return JSON.parse(raw);
  } catch {
    return {};
  }
}

async function saveAllLogs(logs: Record<string, DayLog>): Promise<void> {
  await AsyncStorage.setItem(DAILY_LOG_KEY, JSON.stringify(logs));
}

export function useDailyLog(date?: string) {
  const dateKey = date ?? todayKey();
  const [log, setLog] = useState<DayLog>({ date: dateKey, entries: [] });
  const [loaded, setLoaded] = useState(false);

  const reload = useCallback(async () => {
    const all = await loadAllLogs();
    setLog(all[dateKey] ?? { date: dateKey, entries: [] });
    setLoaded(true);
  }, [dateKey]);

  useEffect(() => {
    reload();
  }, [reload]);

  const addEntry = useCallback(
    async (dish: {
      dish_id: string;
      dish_name: string;
      portion_calories: number;
      protein_g: number;
      fat_g: number;
      carb_g: number;
    }, portionCount: number = 1) => {
      const entry: FoodEntry = {
        id: uid(),
        dish_id: dish.dish_id,
        dish_name: dish.dish_name,
        portion: portionCount,
        calories: Math.round(dish.portion_calories * portionCount),
        protein: Math.round(dish.protein_g * portionCount * 10) / 10,
        fat: Math.round(dish.fat_g * portionCount * 10) / 10,
        carb: Math.round(dish.carb_g * portionCount * 10) / 10,
        timestamp: Date.now(),
      };

      const all = await loadAllLogs();
      const day = all[dateKey] ?? { date: dateKey, entries: [] };
      day.entries.push(entry);
      all[dateKey] = day;
      await saveAllLogs(all);
      setLog({ ...day });
      return entry;
    },
    [dateKey],
  );

  const removeEntry = useCallback(
    async (entryId: string) => {
      const all = await loadAllLogs();
      const day = all[dateKey] ?? { date: dateKey, entries: [] };
      day.entries = day.entries.filter((e) => e.id !== entryId);
      all[dateKey] = day;
      await saveAllLogs(all);
      setLog({ ...day });
    },
    [dateKey],
  );

  const updateEntry = useCallback(
    async (entryId: string, newPortion: number) => {
      const all = await loadAllLogs();
      const day = all[dateKey] ?? { date: dateKey, entries: [] };
      const entry = day.entries.find((e) => e.id === entryId);
      if (!entry) return;
      const ratio = newPortion / entry.portion;
      entry.calories = Math.round(entry.calories * ratio);
      entry.protein = Math.round(entry.protein * ratio * 10) / 10;
      entry.fat = Math.round(entry.fat * ratio * 10) / 10;
      entry.carb = Math.round(entry.carb * ratio * 10) / 10;
      entry.portion = newPortion;
      all[dateKey] = day;
      await saveAllLogs(all);
      setLog({ ...day });
    },
    [dateKey],
  );

  const totals = log.entries.reduce(
    (acc, e) => ({
      calories: acc.calories + e.calories,
      protein: acc.protein + e.protein,
      fat: acc.fat + e.fat,
      carb: acc.carb + e.carb,
    }),
    { calories: 0, protein: 0, fat: 0, carb: 0 },
  );

  const getAllLogs = useCallback(async (): Promise<Record<string, DayLog>> => {
    return loadAllLogs();
  }, []);

  return { log, loaded, addEntry, removeEntry, updateEntry, totals, reload, getAllLogs };
}

export { loadAllLogs };
