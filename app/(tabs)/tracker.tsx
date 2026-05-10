import React, { useCallback, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Dimensions,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useFocusEffect } from '@react-navigation/core';
import { useRouter } from 'expo-router';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { MEAL_PLAN_KEY, MEAL_COMPLETIONS_KEY, DIET_START_KEY } from '@/constants/storage-keys';
import { useProfile } from '@/hooks/use-profile';

const SCREEN_W = Dimensions.get('window').width;

const DAY_NAMES = ['Pazartesi', 'Sali', 'Carsamba', 'Persembe', 'Cuma', 'Cumartesi', 'Pazar'];
const DAY_SHORT = ['Pzt', 'Sal', 'Car', 'Per', 'Cum', 'Cmt', 'Paz'];
const MEAL_KEYS = ['kahvalti', 'ara_ogun_1', 'ogle', 'ara_ogun_2', 'aksam', 'gece'] as const;
const MEAL_ICONS: Record<string, string> = {
  kahvalti: '🌅', ara_ogun_1: '🍎', ogle: '🍽️',
  ara_ogun_2: '🥜', aksam: '🌙', gece: '🍵',
};

interface FoodItem { name: string; grams: number; calories: number }
interface MealData { items: FoodItem[]; total_calories: number }
interface DayPlan { day: number; note?: string; meals: Record<string, MealData>; total_calories: number }
interface ExtraFood { id: string; name: string; grams: number; calories: number }
interface MealLog { skippedIndices: number[]; extras: ExtraFood[] }
type CompletionMap = Record<number, Record<string, MealLog>>;

interface DayStat {
  dayIndex: number;
  planned: number;
  actual: number;
  deficit: number;
  mealsCompleted: number;
  mealsTotal: number;
  status: 'perfect' | 'good' | 'over' | 'incomplete' | 'none';
}

export default function TrackerScreen() {
  const insets = useSafeAreaInsets();
  const router = useRouter();
  const { profile } = useProfile();

  const [plan, setPlan] = useState<DayPlan[]>([]);
  const [completions, setCompletions] = useState<CompletionMap>({});
  const [dietStart, setDietStart] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const todayIndex = (new Date().getDay() + 6) % 7;
  const target = profile.daily_calorie_target || 2200;
  const isGainGoal = profile.diet_goal === 'gain';

  useFocusEffect(
    useCallback(() => {
      let active = true;
      (async () => {
        try {
          const [rawPlan, rawComp, rawStart] = await Promise.all([
            AsyncStorage.getItem(MEAL_PLAN_KEY),
            AsyncStorage.getItem(MEAL_COMPLETIONS_KEY),
            AsyncStorage.getItem(DIET_START_KEY),
          ]);
          if (!active) return;
          setPlan(rawPlan ? JSON.parse(rawPlan) : []);
          setCompletions(rawComp ? JSON.parse(rawComp) : {});
          setDietStart(rawStart);
        } catch { /* ignore */ }
        if (active) setLoading(false);
      })();
      return () => { active = false; };
    }, []),
  );

  const dayStats: DayStat[] = useMemo(() => {
    if (plan.length === 0) return [];
    return plan.map((dp, idx) => {
      const dayComp = completions[idx] ?? {};
      let planned = 0;
      let actual = 0;
      let mealsCompleted = 0;
      let mealsTotal = 0;

      MEAL_KEYS.forEach((key) => {
        const meal = dp.meals[key];
        if (!meal) return;
        mealsTotal++;
        const log: MealLog = dayComp[key] ?? { skippedIndices: [], extras: [] };
        const hasInteraction = log.skippedIndices.length > 0 || log.extras.length > 0
          || (Object.keys(dayComp).includes(key));

        planned += meal.total_calories;
        const eaten = meal.items.reduce(
          (s, item, i) => s + (log.skippedIndices.includes(i) ? 0 : item.calories), 0,
        );
        const extras = log.extras.reduce((s, e) => s + e.calories, 0);
        actual += eaten + extras;
        if (hasInteraction) mealsCompleted++;
      });

      let status: DayStat['status'] = 'none';
      if (mealsCompleted > 0) {
        const ratio = actual / planned;
        if (ratio <= 1.02) status = 'perfect';
        else if (ratio <= 1.1) status = 'good';
        else status = 'over';
      } else if (idx <= todayIndex) {
        status = idx === todayIndex ? 'none' : 'incomplete';
      }

      return { dayIndex: idx, planned, actual, deficit: planned - actual, mealsCompleted, mealsTotal, status };
    });
  }, [plan, completions, todayIndex]);

  const weekTotals = useMemo(() => {
    let perfectDays = 0;
    let overDays = 0;
    for (const d of dayStats) {
      if (d.mealsCompleted > 0) {
        if (d.status === 'perfect' || d.status === 'good') perfectDays++;
        if (d.status === 'over') overDays++;
      }
    }
    return { perfectDays, overDays };
  }, [dayStats]);

  const chartValues = useMemo(() => {
    return dayStats.map((d) => {
      if (d.mealsCompleted === 0) return { value: 0, hasData: false };
      if (isGainGoal) return { value: d.actual, hasData: true };
      const deficit = target - d.actual;
      return { value: Math.max(deficit, 0), hasData: true };
    });
  }, [dayStats, isGainGoal, target]);

  const maxChartVal = useMemo(() => {
    const vals = chartValues.filter((c) => c.hasData).map((c) => c.value);
    if (vals.length === 0) return target;
    return Math.max(...vals, isGainGoal ? target : target);
  }, [chartValues, target, isGainGoal]);

  const todayStat = dayStats[todayIndex];

  if (loading) {
    return <View style={s.center}><ActivityIndicator size="large" color="#16a34a" /></View>;
  }

  if (plan.length === 0) {
    return (
      <View style={s.root}>
        <View style={[s.header, { paddingTop: insets.top + 8 }]}>
          <Text style={s.headerTitle}>Takip</Text>
          <Text style={s.headerSub}>Diyet cizelgen</Text>
        </View>
        <View style={s.center}>
          <Text style={s.emptyIcon}>📊</Text>
          <Text style={s.emptyTitle}>Henuz diyet planin yok</Text>
          <Text style={s.emptyDesc}>Diyet sekmesinden bir plan olustur,{'\n'}sonra burada takip et.</Text>
        </View>
      </View>
    );
  }

  const todayActual = todayStat && todayStat.mealsCompleted > 0 ? todayStat.actual : 0;
  const todayDeficit = target - todayActual;

  return (
    <View style={s.root}>
      <View style={[s.header, { paddingTop: insets.top + 8 }]}>
        <Text style={s.headerTitle}>Takip</Text>
        <Text style={s.headerSub}>
          {dietStart ? `Baslangic: ${dietStart}` : 'Haftalik diyet takibi'}
        </Text>
      </View>

      <ScrollView contentContainerStyle={s.scroll}>
        {/* ── Today's Hero Card ── */}
        <View style={s.heroCard}>
          <Text style={s.heroLabel}>
            {isGainGoal ? 'Bugun Alinan Kalori' : 'Bugunun Kalori Acigi'}
          </Text>
          {isGainGoal ? (
            <Text style={[s.heroNum, { color: todayActual >= target ? '#16a34a' : '#3b82f6' }]}>
              {todayActual}
            </Text>
          ) : (
            <Text style={[s.heroNum, { color: todayDeficit >= 0 ? '#16a34a' : '#ef4444' }]}>
              {todayDeficit >= 0 ? todayDeficit : 0}
            </Text>
          )}
          <Text style={s.heroUnit}>kcal</Text>

          <View style={s.heroInfoRow}>
            <View style={s.heroInfoItem}>
              <Text style={s.heroInfoValue}>{target}</Text>
              <Text style={s.heroInfoLabel}>{isGainGoal ? 'Hedef' : 'Gunluk ihtiyac'}</Text>
            </View>
            <View style={s.heroInfoDivider} />
            <View style={s.heroInfoItem}>
              <Text style={[s.heroInfoValue, { color: '#16a34a' }]}>{todayActual}</Text>
              <Text style={s.heroInfoLabel}>Alinan</Text>
            </View>
            <View style={s.heroInfoDivider} />
            <View style={s.heroInfoItem}>
              <Text style={[s.heroInfoValue, {
                color: todayDeficit >= 0 ? '#3b82f6' : '#ef4444',
              }]}>
                {Math.abs(todayDeficit)}
              </Text>
              <Text style={s.heroInfoLabel}>{todayDeficit >= 0 ? 'Kalan' : 'Fazla'}</Text>
            </View>
          </View>

          {!isGainGoal && todayDeficit < 0 && (
            <View style={s.heroWarn}>
              <Text style={s.heroWarnText}>{Math.abs(todayDeficit)} kcal fazla alindi!</Text>
            </View>
          )}
          {isGainGoal && todayActual < target && todayActual > 0 && (
            <View style={[s.heroWarn, { backgroundColor: '#eff6ff' }]}>
              <Text style={[s.heroWarnText, { color: '#2563eb' }]}>
                {target - todayActual} kcal daha alman gerekiyor
              </Text>
            </View>
          )}
        </View>

        {/* ── Weekly Chart ── */}
        <View style={s.chartCard}>
          <Text style={s.chartTitle}>
            {isGainGoal ? 'Haftalik Alinan Kalori' : 'Haftalik Kalori Acigi'}
          </Text>
          <View style={s.chartArea}>
            {isGainGoal && maxChartVal > 0 && (
              <View style={[s.targetLine, { bottom: `${(target / maxChartVal) * 100}%` }]}>
                <Text style={s.targetLabel}>{target}</Text>
              </View>
            )}
            <View style={s.barsRow}>
              {dayStats.map((d, idx) => {
                const cv = chartValues[idx];
                const barH = maxChartVal > 0 && cv.hasData ? (cv.value / maxChartVal) * 100 : 0;
                const isToday = d.dayIndex === todayIndex;

                let barColor: string;
                if (!cv.hasData) {
                  barColor = '#d1d5db';
                } else if (isGainGoal) {
                  barColor = d.actual >= target ? '#16a34a' : '#3b82f6';
                } else {
                  barColor = d.status === 'over' ? '#ef4444' : '#16a34a';
                }

                return (
                  <View key={d.dayIndex} style={s.barCol}>
                    <View style={s.barTrack}>
                      {cv.hasData ? (
                        <View style={[s.barActual, {
                          height: `${Math.max(barH, 3)}%`,
                          backgroundColor: barColor,
                        }]} />
                      ) : (
                        <View style={[s.barActual, {
                          height: '3%',
                          backgroundColor: '#d1d5db',
                        }]} />
                      )}
                    </View>
                    {cv.hasData && (
                      <Text style={s.barValue}>{cv.value}</Text>
                    )}
                    <Text style={[s.barDay, isToday && s.barDayToday]}>
                      {DAY_SHORT[d.dayIndex]}
                    </Text>
                    {isToday && <View style={s.todayDot} />}
                  </View>
                );
              })}
            </View>
          </View>
        </View>

        {/* ── Week summary: only 2 cards ── */}
        <View style={s.statsRow}>
          <View style={[s.statCard, { borderColor: '#dcfce7' }]}>
            <Text style={[s.statNum, { color: '#16a34a' }]}>{weekTotals.perfectDays}</Text>
            <Text style={s.statLabel}>Basarili gun</Text>
          </View>
          <View style={[s.statCard, { borderColor: '#fee2e2' }]}>
            <Text style={[s.statNum, { color: '#ef4444' }]}>{weekTotals.overDays}</Text>
            <Text style={s.statLabel}>Asim gun</Text>
          </View>
        </View>

        {/* ── Day-by-day detail ── */}
        <Text style={s.sectionTitle}>Gun Gun Detay</Text>
        {dayStats.map((d) => {
          const isToday = d.dayIndex === todayIndex;
          const isFuture = d.dayIndex > todayIndex;
          const dayPlan = plan[d.dayIndex];
          const note = dayPlan?.note || '';

          const borderColor =
            d.status === 'perfect' || d.status === 'good' ? '#16a34a' :
            d.status === 'over' ? '#ef4444' :
            d.status === 'incomplete' ? '#9ca3af' :
            '#e5e7eb';
          const bgColor =
            d.status === 'perfect' || d.status === 'good' ? '#f0fdf4' :
            d.status === 'over' ? '#fef2f2' :
            d.status === 'incomplete' ? '#f3f4f6' :
            '#fff';

          return (
            <View key={d.dayIndex} style={[s.dayCard, { borderColor, backgroundColor: bgColor }, isToday && s.dayCardToday]}>
              <View style={s.dayCardHeader}>
                <View style={s.dayNameWrap}>
                  <Text style={[s.dayName, isToday && s.dayNameToday]}>
                    {isToday ? 'BUGUN' : DAY_NAMES[d.dayIndex]}
                  </Text>
                  {isToday && <View style={s.todayBadge}><Text style={s.todayBadgeText}>Bugun</Text></View>}
                </View>
                <StatusBadge status={d.status} isFuture={isFuture} />
              </View>

              {note ? <Text style={s.dayNote}>{note}</Text> : null}

              <View style={s.dayCardFooter}>
                <Text style={s.dayFootLabel}>Plan: {d.planned} kcal</Text>
                {d.mealsCompleted > 0 && (
                  <Text style={[s.dayFootLabel, {
                    color: d.actual > target ? '#ef4444' : '#16a34a',
                    fontWeight: '700',
                  }]}>
                    {isGainGoal ? `Alinan: ${d.actual}` : `Acik: ${Math.max(target - d.actual, 0)}`} kcal
                  </Text>
                )}
                {d.mealsCompleted > 0 && (
                  <Text style={s.dayFootLabel}>{d.mealsCompleted}/{d.mealsTotal} ogun</Text>
                )}
              </View>

              <Pressable
                style={s.viewListBtn}
                onPress={() => {
                  AsyncStorage.setItem('@app:selected_day', String(d.dayIndex)).then(() => {
                    router.push('/(tabs)/diet');
                  });
                }}
              >
                <Text style={s.viewListBtnText}>Listeyi goruntule</Text>
              </Pressable>
            </View>
          );
        })}

        <View style={{ height: 40 }} />
      </ScrollView>
    </View>
  );
}

function StatusBadge({ status, isFuture }: { status: DayStat['status']; isFuture: boolean }) {
  if (isFuture) return <View style={[s.badge, s.badgeNone]}><Text style={s.badgeTextNone}>Gelecek</Text></View>;
  switch (status) {
    case 'perfect': return <View style={[s.badge, s.badgePerfect]}><Text style={s.badgeTextOk}>Basarili</Text></View>;
    case 'good': return <View style={[s.badge, s.badgeGood]}><Text style={s.badgeTextOk}>Iyi</Text></View>;
    case 'over': return <View style={[s.badge, s.badgeOver]}><Text style={s.badgeTextOver}>Asim</Text></View>;
    case 'incomplete': return <View style={[s.badge, s.badgeIncomplete]}><Text style={s.badgeTextInc}>Bos</Text></View>;
    default: return <View style={[s.badge, s.badgeNone]}><Text style={s.badgeTextNone}>-</Text></View>;
  }
}

const CHART_H = 180;
const BAR_W = (SCREEN_W - 80) / 7;

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#f8faf8' },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center', padding: 32 },
  header: { backgroundColor: '#16a34a', paddingHorizontal: 20, paddingBottom: 14 },
  headerTitle: { color: '#fff', fontSize: 22, fontWeight: '700' },
  headerSub: { color: 'rgba(255,255,255,0.8)', fontSize: 13, marginTop: 2 },
  scroll: { padding: 16 },

  emptyIcon: { fontSize: 56, marginBottom: 16 },
  emptyTitle: { fontSize: 20, fontWeight: '700', color: '#374151', marginBottom: 8 },
  emptyDesc: { fontSize: 14, color: '#6b7280', textAlign: 'center', lineHeight: 22 },

  // Hero card
  heroCard: {
    backgroundColor: '#fff', borderRadius: 20, padding: 24,
    alignItems: 'center', marginBottom: 16,
    borderWidth: 1, borderColor: '#e5e7eb',
  },
  heroLabel: { fontSize: 14, fontWeight: '600', color: '#6b7280', marginBottom: 8 },
  heroNum: { fontSize: 56, fontWeight: '900', lineHeight: 64 },
  heroUnit: { fontSize: 16, color: '#9ca3af', fontWeight: '600', marginTop: 2 },
  heroInfoRow: {
    flexDirection: 'row', alignItems: 'center',
    marginTop: 20, width: '100%',
    backgroundColor: '#f9fafb', borderRadius: 14, padding: 14,
  },
  heroInfoItem: { flex: 1, alignItems: 'center' },
  heroInfoValue: { fontSize: 18, fontWeight: '800', color: '#1f2937' },
  heroInfoLabel: { fontSize: 11, color: '#9ca3af', marginTop: 3 },
  heroInfoDivider: { width: 1, height: 32, backgroundColor: '#e5e7eb' },
  heroWarn: {
    marginTop: 12, backgroundColor: '#fef2f2',
    borderRadius: 10, paddingHorizontal: 16, paddingVertical: 8,
  },
  heroWarnText: { fontSize: 12, fontWeight: '600', color: '#dc2626' },

  // Chart
  chartCard: {
    backgroundColor: '#fff', borderRadius: 20, padding: 20,
    marginBottom: 16, borderWidth: 1, borderColor: '#e5e7eb',
  },
  chartTitle: { fontSize: 15, fontWeight: '700', color: '#1f2937', marginBottom: 16 },
  chartArea: { height: CHART_H, position: 'relative' },
  targetLine: {
    position: 'absolute', left: 0, right: 0, height: 1,
    borderTopWidth: 1, borderTopColor: '#d1d5db', borderStyle: 'dashed',
    flexDirection: 'row', alignItems: 'flex-start', zIndex: 2,
  },
  targetLabel: {
    fontSize: 9, color: '#9ca3af', backgroundColor: '#fff',
    paddingHorizontal: 4, position: 'absolute', right: 0, top: -8,
  },
  barsRow: {
    flex: 1, flexDirection: 'row', alignItems: 'flex-end',
    justifyContent: 'space-between', paddingTop: 10,
  },
  barCol: { width: BAR_W, alignItems: 'center' },
  barTrack: {
    width: BAR_W * 0.55, height: CHART_H - 50,
    justifyContent: 'flex-end', position: 'relative',
  },
  barActual: {
    position: 'absolute', bottom: 0, left: 0, right: 0,
    borderRadius: 6,
  },
  barValue: { fontSize: 9, color: '#6b7280', marginTop: 4, fontWeight: '600' },
  barDay: { fontSize: 11, color: '#6b7280', marginTop: 2, fontWeight: '600' },
  barDayToday: { color: '#16a34a', fontWeight: '800' },
  todayDot: {
    width: 5, height: 5, borderRadius: 3,
    backgroundColor: '#16a34a', marginTop: 3,
  },

  // Stats (2 cards only)
  statsRow: { flexDirection: 'row', gap: 10, marginBottom: 20 },
  statCard: {
    flex: 1, backgroundColor: '#fff', borderRadius: 14,
    padding: 16, alignItems: 'center',
    borderWidth: 1.5,
  },
  statNum: { fontSize: 28, fontWeight: '900' },
  statLabel: { fontSize: 12, color: '#6b7280', marginTop: 4, fontWeight: '600' },

  sectionTitle: { fontSize: 16, fontWeight: '700', color: '#1f2937', marginBottom: 12 },

  // Day cards
  dayCard: { borderRadius: 14, padding: 14, marginBottom: 10, borderWidth: 1.5 },
  dayCardToday: { borderWidth: 2.5 },
  dayCardHeader: {
    flexDirection: 'row', justifyContent: 'space-between',
    alignItems: 'center', marginBottom: 8,
  },
  dayNameWrap: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  dayName: { fontSize: 14, fontWeight: '700', color: '#374151' },
  dayNameToday: { color: '#16a34a' },
  todayBadge: {
    backgroundColor: '#16a34a', borderRadius: 6,
    paddingHorizontal: 8, paddingVertical: 2,
  },
  todayBadgeText: { color: '#fff', fontSize: 10, fontWeight: '700' },

  mealMiniRow: { flexDirection: 'row', gap: 10, marginBottom: 8 },
  mealMiniItem: { flexDirection: 'row', alignItems: 'center', gap: 3 },
  mealDot: { width: 8, height: 8, borderRadius: 4 },
  mealMiniLabel: { fontSize: 14 },

  dayNote: {
    fontSize: 13, color: '#4b5563', fontStyle: 'italic',
    marginBottom: 8, lineHeight: 18,
  },
  dayCardFooter: { flexDirection: 'row', gap: 12, marginBottom: 8 },
  dayFootLabel: { fontSize: 12, color: '#6b7280' },
  viewListBtn: {
    backgroundColor: '#f3f4f6', borderRadius: 8,
    paddingVertical: 8, alignItems: 'center',
    borderWidth: 1, borderColor: '#e5e7eb',
  },
  viewListBtnText: { fontSize: 12, fontWeight: '600', color: '#16a34a' },

  badge: { borderRadius: 8, paddingHorizontal: 10, paddingVertical: 3 },
  badgePerfect: { backgroundColor: '#dcfce7' },
  badgeGood: { backgroundColor: '#dbeafe' },
  badgeOver: { backgroundColor: '#fee2e2' },
  badgeIncomplete: { backgroundColor: '#f3f4f6' },
  badgeNone: { backgroundColor: '#f9fafb' },
  badgeTextOk: { fontSize: 11, fontWeight: '700', color: '#15803d' },
  badgeTextOver: { fontSize: 11, fontWeight: '700', color: '#dc2626' },
  badgeTextInc: { fontSize: 11, fontWeight: '700', color: '#6b7280' },
  badgeTextNone: { fontSize: 11, fontWeight: '700', color: '#9ca3af' },
});
