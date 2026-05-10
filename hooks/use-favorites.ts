import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useState } from 'react';

import { FAVORITES_KEY } from '@/constants/storage-keys';

export interface FavoriteDish {
  dish_id: string;
  display_name: string;
  category: string;
  portion_calories: number;
  protein_g: number;
  fat_g: number;
  carb_g: number;
  portion_size: string;
}

async function loadFavorites(): Promise<FavoriteDish[]> {
  const raw = await AsyncStorage.getItem(FAVORITES_KEY);
  if (!raw) return [];
  try {
    return JSON.parse(raw);
  } catch {
    return [];
  }
}

async function saveFavorites(favs: FavoriteDish[]): Promise<void> {
  await AsyncStorage.setItem(FAVORITES_KEY, JSON.stringify(favs));
}

export function useFavorites() {
  const [favorites, setFavorites] = useState<FavoriteDish[]>([]);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    loadFavorites().then((f) => {
      setFavorites(f);
      setLoaded(true);
    });
  }, []);

  const isFavorite = useCallback(
    (dish_id: string) => favorites.some((f) => f.dish_id === dish_id),
    [favorites],
  );

  const toggleFavorite = useCallback(
    async (dish: FavoriteDish) => {
      let updated: FavoriteDish[];
      if (favorites.some((f) => f.dish_id === dish.dish_id)) {
        updated = favorites.filter((f) => f.dish_id !== dish.dish_id);
      } else {
        updated = [...favorites, dish];
      }
      setFavorites(updated);
      await saveFavorites(updated);
    },
    [favorites],
  );

  const removeFavorite = useCallback(
    async (dish_id: string) => {
      const updated = favorites.filter((f) => f.dish_id !== dish_id);
      setFavorites(updated);
      await saveFavorites(updated);
    },
    [favorites],
  );

  return { favorites, loaded, isFavorite, toggleFavorite, removeFavorite };
}
