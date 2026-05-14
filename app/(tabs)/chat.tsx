import AsyncStorage from '@react-native-async-storage/async-storage';
import * as Clipboard from 'expo-clipboard';
import * as ImagePicker from 'expo-image-picker';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActionSheetIOS,
  ActivityIndicator,
  Alert,
  Animated,
  Dimensions,
  FlatList,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  ToastAndroid,
  TouchableOpacity,
  View,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { API_BASE_URL } from '@/constants/api';

// ── Types ────────────────────────────────────────────────────────────────────

interface Message {
  id: string;
  role: 'user' | 'bot';
  text: string;
  imageUri?: string;
  intent?: string;
  source?: string;
  input_tokens?: number;
  output_tokens?: number;
  rag_docs?: number;
  gemini_reply?: string;
  gemini_model_used?: string;
  gemini_error?: string;
}

interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
  updatedAt: number;
}

const STORAGE_KEY = '@chat_conversations';
const DRAWER_WIDTH = Dimensions.get('window').width * 0.78;

// ── Suggestions ──────────────────────────────────────────────────────────────

const SUGGESTIONS = [
  'Baklava kaç kalori?',
  'Mercimek Çorbası diyete uygun mu?',
  'Adana Kebap besin değerleri',
  'Baklava mı Sütlaç mı?',
  'En düşük kalorili tatlı?',
  'Lahmacun tüketim önerisi',
];

// ── Shared picker options ────────────────────────────────────────────────────

const PICKER_OPTIONS: ImagePicker.ImagePickerOptions = {
  mediaTypes: ['images'],
  allowsEditing: true,
  aspect: [1, 1],
  quality: 0.7,
};

function generateTitle(firstMessage: string): string {
  const cleaned = firstMessage.trim().slice(0, 40);
  return cleaned.length < firstMessage.trim().length ? cleaned + '...' : cleaned;
}

// ── Component ────────────────────────────────────────────────────────────────

export default function ChatScreen() {
  const insets = useSafeAreaInsets();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const listRef = useRef<FlatList>(null);

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const drawerAnim = useRef(new Animated.Value(-DRAWER_WIDTH)).current;

  // ── Persistence ──

  const loadConversations = useCallback(async () => {
    try {
      const raw = await AsyncStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed: Conversation[] = JSON.parse(raw);
        parsed.sort((a, b) => b.updatedAt - a.updatedAt);
        setConversations(parsed);
      }
    } catch {}
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  const saveConversations = useCallback(async (convs: Conversation[]) => {
    try {
      await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(convs));
    } catch {
      Alert.alert('Hata', 'Sohbet kaydedilemedi');
    }
  }, []);

  const saveCurrentChat = useCallback(async () => {
    if (messages.length === 0) {
      if (Platform.OS === 'android') {
        ToastAndroid.show('Kaydedilecek mesaj yok', ToastAndroid.SHORT);
      }
      return;
    }

    try {
      const raw = await AsyncStorage.getItem(STORAGE_KEY);
      let allConvs: Conversation[] = raw ? JSON.parse(raw) : [];
      const now = Date.now();

      if (activeConvId) {
        allConvs = allConvs.map((c) =>
          c.id === activeConvId ? { ...c, messages, updatedAt: now } : c,
        );
      } else {
        const firstUserMsg = messages.find((m) => m.role === 'user');
        const title = firstUserMsg ? generateTitle(firstUserMsg.text) : 'Yeni Sohbet';
        const newId = now.toString() + Math.random().toString(36).slice(2, 6);
        allConvs.push({
          id: newId,
          title,
          messages,
          createdAt: now,
          updatedAt: now,
        });
        setActiveConvId(newId);
      }

      allConvs.sort((a, b) => b.updatedAt - a.updatedAt);
      await AsyncStorage.setItem(STORAGE_KEY, JSON.stringify(allConvs));
      setConversations(allConvs);

      if (Platform.OS === 'android') {
        ToastAndroid.show('Sohbet kaydedildi', ToastAndroid.SHORT);
      } else {
        Alert.alert('', 'Sohbet kaydedildi');
      }
    } catch {
      Alert.alert('Hata', 'Sohbet kaydedilemedi');
    }
  }, [messages, activeConvId]);

  // ── Drawer ──

  const openDrawer = useCallback(() => {
    setDrawerOpen(true);
    Animated.timing(drawerAnim, {
      toValue: 0,
      duration: 250,
      useNativeDriver: true,
    }).start();
  }, [drawerAnim]);

  const closeDrawer = useCallback(() => {
    Animated.timing(drawerAnim, {
      toValue: -DRAWER_WIDTH,
      duration: 200,
      useNativeDriver: true,
    }).start(() => setDrawerOpen(false));
  }, [drawerAnim]);

  const selectConversation = useCallback(
    (conv: Conversation) => {
      setMessages(conv.messages);
      setActiveConvId(conv.id);
      closeDrawer();
    },
    [closeDrawer],
  );

  const startNewChat = useCallback(() => {
    setMessages([]);
    setActiveConvId(null);
    closeDrawer();
  }, [closeDrawer]);

  const deleteConversation = useCallback(
    (convId: string) => {
      Alert.alert('Sohbeti Sil', 'Bu sohbet kalici olarak silinecek.', [
        { text: 'Iptal', style: 'cancel' },
        {
          text: 'Sil',
          style: 'destructive',
          onPress: () => {
            const updated = conversations.filter((c) => c.id !== convId);
            setConversations(updated);
            saveConversations(updated);
            if (activeConvId === convId) {
              setMessages([]);
              setActiveConvId(null);
            }
          },
        },
      ]);
    },
    [conversations, activeConvId, saveConversations],
  );

  // ── Copy message ──

  const copyMessage = useCallback((text: string) => {
    Clipboard.setStringAsync(text);
    if (Platform.OS === 'android') {
      ToastAndroid.show('Mesaj kopyalandi', ToastAndroid.SHORT);
    } else {
      Alert.alert('', 'Mesaj kopyalandi');
    }
  }, []);

  // ── Helpers ──

  const uid = () => Date.now().toString() + Math.random().toString(36).slice(2, 6);

  const addMsg = useCallback(
    (role: 'user' | 'bot', text: string, extra?: Partial<Message>) => {
      const msg: Message = { id: uid(), role, text, ...extra };
      setMessages((prev) => [...prev, msg]);
      setTimeout(() => listRef.current?.scrollToEnd({ animated: true }), 120);
      return msg;
    },
    [],
  );

  // ── Send text message ──

  const sendText = useCallback(
    async (text?: string) => {
      const question = (text ?? input).trim();
      if (!question || loading) return;

      addMsg('user', question);
      setInput('');
      setLoading(true);
      Keyboard.dismiss();

      try {
        const res = await fetch(`${API_BASE_URL}/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: question, compare_with_gemini: true }),
        });
        let data: Record<string, unknown> = {};
        try {
          data = (await res.json()) as Record<string, unknown>;
        } catch {
          addMsg(
            'bot',
            `Sunucu yaniti JSON degil (HTTP ${res.status}).\nAdres: ${API_BASE_URL}\nconstants/api.ts > LOCAL_IP guncel mi?`,
          );
          return;
        }
        if (!res.ok) {
          const detail = data.detail ?? data.message ?? data.error ?? JSON.stringify(data);
          addMsg(
            'bot',
            `Sunucu hatasi HTTP ${res.status}.\n${String(detail)}\n\nIstek adresi: ${API_BASE_URL}`,
          );
          return;
        }
        addMsg('bot', (data.reply as string) ?? 'Bir hata olustu.', {
          intent: data.intent as string | undefined,
          source: data.source as string | undefined,
          input_tokens: data.input_tokens as number | undefined,
          output_tokens: data.output_tokens as number | undefined,
          rag_docs: data.rag_docs as number | undefined,
          gemini_reply: data.gemini_reply as string | undefined,
          gemini_model_used: data.gemini_model_used as string | undefined,
          gemini_error: data.gemini_error as string | undefined,
        });
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        addMsg(
          'bot',
          `Baglanti basarisiz: ${msg}\n\nHedef: ${API_BASE_URL}\n` +
            `IP degistirdiyseniz constants/api.ts icindeki LOCAL_IP ile bilgisayarinizin (ipconfig) IPv4 adresi birebir ayni olmali. ` +
            `Backend: uvicorn 0.0.0.0:8000 ile calismali.`,
        );
      } finally {
        setLoading(false);
      }
    },
    [input, loading, addMsg],
  );

  // ── Process picked image (shared by camera & gallery) ──

  const processImage = useCallback(
    async (uri: string) => {
      addMsg('user', 'Bir tatli fotografladim', { imageUri: uri });
      setLoading(true);

      try {
        const formData = new FormData();
        formData.append('file', { uri, name: 'photo.jpg', type: 'image/jpeg' } as any);

        const predictRes = await fetch(`${API_BASE_URL}/predict`, {
          method: 'POST',
          body: formData,
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        const predictData = await predictRes.json();

        if (!predictData.dessert) {
          addMsg('bot', 'Fotograftaki tatliyi tanimlayamadim. Farkli bir aciyla tekrar dener misin?');
          return;
        }

        const dessertName = predictData.dessert.replace(/_/g, ' ');
        const confidence = (predictData.confidence * 100).toFixed(0);

        const infoRes = await fetch(`${API_BASE_URL}/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: `${dessertName} hakkında bilgi ver`,
            compare_with_gemini: true,
          }),
        });
        const infoData = await infoRes.json();

        addMsg(
          'bot',
          `Bu bir ${dessertName}! (%${confidence} emin)\n\n` +
            `${infoData.reply ?? ''}\n\n` +
            `Bu tatli hakkinda sormak istedigin bir sey var mi? ` +
            `Ornegin kalorisi, diyet uygunlugu veya besin degerleri gibi.`,
          {
            intent: 'foto_analiz',
            source: infoData.source,
            input_tokens: infoData.input_tokens,
            output_tokens: infoData.output_tokens,
            rag_docs: infoData.rag_docs,
            gemini_reply: infoData.gemini_reply,
            gemini_model_used: infoData.gemini_model_used,
            gemini_error: infoData.gemini_error,
          },
        );
      } catch {
        addMsg('bot', 'Fotograf analiz edilirken hata olustu. Sunucu baglantisini kontrol et.');
      } finally {
        setLoading(false);
      }
    },
    [addMsg],
  );

  // ── Pick from camera ──

  const pickFromCamera = useCallback(async () => {
    const perm = await ImagePicker.requestCameraPermissionsAsync();
    if (!perm.granted) {
      Alert.alert('Izin Gerekli', 'Kamera erisimi icin izin vermeniz gerekiyor.');
      return;
    }
    const result = await ImagePicker.launchCameraAsync(PICKER_OPTIONS);
    if (!result.canceled && result.assets[0]) {
      processImage(result.assets[0].uri);
    }
  }, [processImage]);

  // ── Pick from gallery ──

  const pickFromGallery = useCallback(async () => {
    const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted) {
      Alert.alert('Izin Gerekli', 'Galeri erisimi icin izin vermeniz gerekiyor.');
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync(PICKER_OPTIONS);
    if (!result.canceled && result.assets[0]) {
      processImage(result.assets[0].uri);
    }
  }, [processImage]);

  // ── Show source chooser ──

  const showImageOptions = useCallback(() => {
    if (loading) return;

    if (Platform.OS === 'ios') {
      ActionSheetIOS.showActionSheetWithOptions(
        {
          options: ['Iptal', 'Kamera', 'Galeriden Sec'],
          cancelButtonIndex: 0,
        },
        (idx) => {
          if (idx === 1) pickFromCamera();
          else if (idx === 2) pickFromGallery();
        },
      );
    } else {
      Alert.alert('Fotograf Ekle', 'Nereden yuklemek istersin?', [
        { text: 'Kamera', onPress: pickFromCamera },
        { text: 'Galeriden Sec', onPress: pickFromGallery },
        { text: 'Iptal', style: 'cancel' },
      ]);
    }
  }, [loading, pickFromCamera, pickFromGallery]);

  // ── Render message ──

  const SOURCE_LABELS: Record<string, string> = {
    rag_llm: 'RAG + LLM (mT5)',
    scraper: 'Web Scraping',
    rag_scraper: 'RAG + Web Scraping',
    template: 'Sablon',
    template_fallback: 'Sablon (fallback)',
    database: 'Veritabani',
    pattern: 'Kalip Eslestirme',
    system: 'Sistem',
    fallback: 'Genel Yanit',
  };

  const renderMessage = useCallback(
    ({ item }: { item: Message }) => {
      const isUser = item.role === 'user';
      const showMeta = !isUser && item.source;
      const isLLM = item.source === 'rag_llm';
      const isScraper = item.source === 'scraper' || item.source === 'rag_scraper';
      const hasGeminiPanel =
        !isUser &&
        Boolean(
          (item.gemini_reply && item.gemini_reply.length > 0) ||
            (item.gemini_error && item.gemini_error.length > 0),
        );

      const copyFullCompare = () => {
        const parts = [item.text];
        if (item.gemini_reply) parts.push(`--- Gemini ---\n${item.gemini_reply}`);
        if (item.gemini_error) parts.push(`--- Gemini (hata) ---\n${item.gemini_error}`);
        copyMessage(parts.join('\n\n'));
      };

      return (
        <Pressable
          onLongPress={() => copyFullCompare()}
          delayLongPress={400}
          style={[styles.bubble, isUser ? styles.userBubble : styles.botBubble]}
        >
          {!isUser && <Text style={styles.botLabel}>Asistan</Text>}
          {item.imageUri && (
            <Image source={{ uri: item.imageUri }} style={styles.chatImage} resizeMode="cover" />
          )}
          {hasGeminiPanel ? (
            <View style={styles.compareWrap}>
              <View style={[styles.compareCard, styles.compareCardRag]}>
                <Text style={styles.compareCardTitle}>Yerel (RAG + mT5 / sablon)</Text>
                <Text style={styles.messageText}>{item.text}</Text>
              </View>
              <View style={[styles.compareCard, styles.compareCardGemini]}>
                <Text style={styles.compareCardTitle}>
                  Gemini
                  {item.gemini_model_used ? ` · ${item.gemini_model_used}` : ''}
                </Text>
                {item.gemini_reply ? (
                  <Text style={styles.messageText}>{item.gemini_reply}</Text>
                ) : (
                  <Text style={styles.compareGeminiError}>
                    {item.gemini_error ?? 'Yanit alinamadi.'}
                  </Text>
                )}
              </View>
            </View>
          ) : (
            <Text style={[styles.messageText, isUser && styles.userText]}>{item.text}</Text>
          )}

          {showMeta && (
            <View style={styles.metaRow}>
              <View
                style={[
                  styles.metaBadge,
                  isLLM
                    ? styles.metaBadgeLLM
                    : isScraper
                      ? styles.metaBadgeScraper
                      : styles.metaBadgeDB,
                ]}
              >
                <Text
                  style={[
                    styles.metaBadgeText,
                    isLLM
                      ? styles.metaBadgeLLMText
                      : isScraper
                        ? styles.metaBadgeScraperText
                        : styles.metaBadgeDBText,
                  ]}
                >
                  {SOURCE_LABELS[item.source!] ?? item.source}
                </Text>
              </View>
              {isLLM && (item.input_tokens ?? 0) > 0 && (
                <Text style={styles.metaTokens}>
                  {item.input_tokens} in / {item.output_tokens} out token
                  {(item.rag_docs ?? 0) > 0 ? ` · ${item.rag_docs} RAG doc` : ''}
                </Text>
              )}
              {isScraper && (item.rag_docs ?? 0) > 0 && (
                <Text style={styles.metaTokens}>{item.rag_docs} RAG doc</Text>
              )}
            </View>
          )}
        </Pressable>
      );
    },
    [copyMessage],
  );

  // ── Welcome ──

  const showWelcome = messages.length === 0;

  return (
    <View style={styles.root}>
      {/* Drawer overlay */}
      {drawerOpen && (
        <Pressable style={styles.drawerOverlay} onPress={closeDrawer}>
          <Animated.View
            style={[styles.drawer, { transform: [{ translateX: drawerAnim }] }]}
          >
            <Pressable>
              <View style={[styles.drawerHeader, { paddingTop: insets.top + 12 }]}>
                <Text style={styles.drawerTitle}>Sohbetlerim</Text>
                <TouchableOpacity onPress={startNewChat} style={styles.newChatBtn}>
                  <Text style={styles.newChatBtnText}>+ Yeni</Text>
                </TouchableOpacity>
              </View>

              <ScrollView style={styles.drawerList} showsVerticalScrollIndicator={false}>
                {conversations.length === 0 && (
                  <Text style={styles.drawerEmpty}>Henuz sohbet yok</Text>
                )}
                {conversations.map((conv) => {
                  const isActive = conv.id === activeConvId;
                  const msgCount = conv.messages.length;
                  const dateStr = new Date(conv.updatedAt).toLocaleDateString('tr-TR', {
                    day: 'numeric',
                    month: 'short',
                  });

                  return (
                    <TouchableOpacity
                      key={conv.id}
                      style={[styles.drawerItem, isActive && styles.drawerItemActive]}
                      onPress={() => selectConversation(conv)}
                      onLongPress={() => deleteConversation(conv.id)}
                      delayLongPress={600}
                      activeOpacity={0.7}
                    >
                      <View style={styles.drawerItemRow}>
                        <Text style={styles.drawerItemIcon}>
                          {isActive ? '▸' : '○'}
                        </Text>
                        <View style={styles.drawerItemContent}>
                          <Text
                            style={[
                              styles.drawerItemTitle,
                              isActive && styles.drawerItemTitleActive,
                            ]}
                            numberOfLines={1}
                          >
                            {conv.title}
                          </Text>
                          <Text style={styles.drawerItemMeta}>
                            {msgCount} mesaj · {dateStr}
                          </Text>
                        </View>
                      </View>
                    </TouchableOpacity>
                  );
                })}
              </ScrollView>
            </Pressable>
          </Animated.View>
        </Pressable>
      )}

      {/* Header */}
      <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
        <View style={styles.headerRow}>
          <TouchableOpacity onPress={openDrawer} style={styles.hamburger} hitSlop={12}>
            <Text style={styles.hamburgerText}>☰</Text>
          </TouchableOpacity>
          <View style={styles.headerTextWrap}>
            <Text style={styles.headerTitle}>Beslenme Asistani</Text>
            <Text style={styles.headerSub}>Turk Mutfagi Saglikli Beslenme</Text>
          </View>
          <View style={styles.headerActions}>
            {messages.length > 0 && (
              <TouchableOpacity onPress={saveCurrentChat} style={styles.headerActionBtn} hitSlop={12}>
                <Text style={styles.headerActionIcon}>💾</Text>
              </TouchableOpacity>
            )}
            <TouchableOpacity onPress={startNewChat} style={styles.headerActionBtn} hitSlop={12}>
              <Text style={styles.headerActionIcon}>+</Text>
            </TouchableOpacity>
          </View>
        </View>
      </View>

      <KeyboardAvoidingView
        style={styles.flex1}
        behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
      >
        {showWelcome ? (
          <ScrollView
            contentContainerStyle={styles.welcomeContainer}
            keyboardShouldPersistTaps="handled"
            showsVerticalScrollIndicator={false}
          >
            <Text style={styles.welcomeEmoji}>🍽️</Text>
            <Text style={styles.welcomeTitle}>Merhaba!</Text>
            <Text style={styles.welcomeText}>
              Turk yemekleri hakkinda sorular sorabilir veya bir tatli
              fotograflayarak / galeriden secerek tanima yapabilirsin.
            </Text>
            <View style={styles.suggestionsWrap}>
              {SUGGESTIONS.map((s) => (
                <Pressable key={s} style={styles.chip} onPress={() => sendText(s)}>
                  <Text style={styles.chipText}>{s}</Text>
                </Pressable>
              ))}
            </View>
          </ScrollView>
        ) : (
          <FlatList
            ref={listRef}
            data={messages}
            keyExtractor={(m) => m.id}
            renderItem={renderMessage}
            contentContainerStyle={styles.listContent}
            onContentSizeChange={() => listRef.current?.scrollToEnd({ animated: true })}
            keyboardShouldPersistTaps="handled"
          />
        )}

        {loading && (
          <View style={styles.loadingRow}>
            <ActivityIndicator size="small" color="#16a34a" />
            <Text style={styles.loadingText}>Dusunuyorum...</Text>
          </View>
        )}

        {/* Input Bar */}
        <View style={[styles.inputBar, { paddingBottom: Math.max(insets.bottom, 8) }]}>
          <Pressable style={styles.iconBtn} onPress={showImageOptions} disabled={loading}>
            <Text style={styles.iconBtnText}>📷</Text>
          </Pressable>

          <TextInput
            style={styles.textInput}
            placeholder="Bir soru sorun..."
            placeholderTextColor="#9ca3af"
            value={input}
            onChangeText={setInput}
            onSubmitEditing={() => sendText()}
            returnKeyType="send"
            editable={!loading}
            multiline
            maxLength={300}
          />

          <Pressable
            style={[styles.sendBtn, (!input.trim() || loading) && styles.sendBtnDisabled]}
            onPress={() => sendText()}
            disabled={!input.trim() || loading}
          >
            <Text style={styles.sendIcon}>➤</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </View>
  );
}

// ── Styles ───────────────────────────────────────────────────────────────────

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#f8faf8' },
  flex1: { flex: 1 },

  // Drawer
  drawerOverlay: {
    ...StyleSheet.absoluteFillObject,
    zIndex: 100,
    backgroundColor: 'rgba(0,0,0,0.35)',
  },
  drawer: {
    position: 'absolute',
    left: 0,
    top: 0,
    bottom: 0,
    width: DRAWER_WIDTH,
    backgroundColor: '#fff',
    elevation: 16,
    shadowColor: '#000',
    shadowOffset: { width: 4, height: 0 },
    shadowOpacity: 0.25,
    shadowRadius: 12,
  },
  drawerHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 18,
    paddingBottom: 14,
    borderBottomWidth: 1,
    borderBottomColor: '#e5e7eb',
    backgroundColor: '#f0fdf4',
  },
  drawerTitle: { fontSize: 18, fontWeight: '700', color: '#1f2937' },
  newChatBtn: {
    backgroundColor: '#16a34a',
    borderRadius: 16,
    paddingHorizontal: 14,
    paddingVertical: 6,
  },
  newChatBtnText: { color: '#fff', fontSize: 13, fontWeight: '600' },
  drawerList: { flex: 1, paddingTop: 6 },
  drawerEmpty: {
    textAlign: 'center',
    color: '#9ca3af',
    marginTop: 40,
    fontSize: 14,
  },
  drawerItem: {
    paddingHorizontal: 18,
    paddingVertical: 13,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: '#f3f4f6',
  },
  drawerItemActive: { backgroundColor: '#f0fdf4' },
  drawerItemRow: { flexDirection: 'row', alignItems: 'center', gap: 10 },
  drawerItemIcon: { fontSize: 14, color: '#16a34a', width: 16 },
  drawerItemContent: { flex: 1 },
  drawerItemTitle: { fontSize: 14, fontWeight: '500', color: '#1f2937' },
  drawerItemTitleActive: { color: '#16a34a', fontWeight: '600' },
  drawerItemMeta: { fontSize: 11, color: '#9ca3af', marginTop: 2 },

  // Header
  header: { backgroundColor: '#16a34a', paddingHorizontal: 16, paddingBottom: 14 },
  headerRow: { flexDirection: 'row', alignItems: 'center' },
  hamburger: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: 'rgba(255,255,255,0.18)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  hamburgerText: { color: '#fff', fontSize: 20, fontWeight: '700' },
  headerTextWrap: { flex: 1, marginLeft: 12 },
  headerTitle: { color: '#fff', fontSize: 22, fontWeight: '700' },
  headerSub: { color: 'rgba(255,255,255,0.8)', fontSize: 13, marginTop: 2 },
  headerActions: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  headerActionBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: 'rgba(255,255,255,0.18)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerActionIcon: { color: '#fff', fontSize: 18 },

  // Welcome
  welcomeContainer: {
    flexGrow: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 28,
    paddingVertical: 24,
  },
  welcomeEmoji: { fontSize: 56, marginBottom: 12 },
  welcomeTitle: { fontSize: 26, fontWeight: '700', color: '#1f2937', marginBottom: 8 },
  welcomeText: {
    fontSize: 15,
    color: '#6b7280',
    textAlign: 'center',
    lineHeight: 22,
    marginBottom: 28,
  },
  suggestionsWrap: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    gap: 8,
  },
  chip: {
    backgroundColor: '#e8f5e9',
    borderRadius: 20,
    paddingHorizontal: 14,
    paddingVertical: 9,
    borderWidth: 1,
    borderColor: '#c8e6c9',
  },
  chipText: { color: '#2e7d32', fontSize: 13, fontWeight: '500' },

  // Messages
  listContent: { paddingHorizontal: 14, paddingTop: 12, paddingBottom: 8 },
  bubble: {
    maxWidth: '82%',
    borderRadius: 18,
    paddingHorizontal: 16,
    paddingVertical: 11,
    marginVertical: 4,
  },
  userBubble: {
    backgroundColor: '#16a34a',
    alignSelf: 'flex-end',
    borderBottomRightRadius: 4,
  },
  botBubble: {
    backgroundColor: '#fff',
    alignSelf: 'flex-start',
    borderBottomLeftRadius: 4,
    borderWidth: 1,
    borderColor: '#e5e7eb',
  },
  botLabel: { fontSize: 11, fontWeight: '600', color: '#16a34a', marginBottom: 3 },
  messageText: { fontSize: 15, lineHeight: 22, color: '#1f2937' },
  userText: { color: '#fff' },
  chatImage: { width: 200, height: 200, borderRadius: 12, marginBottom: 8 },

  metaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: 8,
    gap: 6,
    flexWrap: 'wrap',
  },
  metaBadge: { paddingHorizontal: 8, paddingVertical: 3, borderRadius: 10 },
  metaBadgeLLM: { backgroundColor: '#eff6ff' },
  metaBadgeScraper: { backgroundColor: '#fef3c7' },
  metaBadgeDB: { backgroundColor: '#f3f4f6' },
  metaBadgeText: { fontSize: 10, fontWeight: '600' },
  metaBadgeLLMText: { color: '#2563eb' },
  metaBadgeScraperText: { color: '#d97706' },
  metaBadgeDBText: { color: '#6b7280' },
  metaTokens: { fontSize: 10, color: '#9ca3af' },

  compareWrap: { marginTop: 2, gap: 10 },
  compareCard: {
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderWidth: 1,
  },
  compareCardRag: {
    backgroundColor: '#f0fdf4',
    borderColor: '#bbf7d0',
  },
  compareCardGemini: {
    backgroundColor: '#faf5ff',
    borderColor: '#e9d5ff',
  },
  compareCardTitle: {
    fontSize: 11,
    fontWeight: '700',
    color: '#374151',
    marginBottom: 6,
    letterSpacing: 0.2,
  },
  compareGeminiError: { fontSize: 14, lineHeight: 20, color: '#b45309' },

  // Loading
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingVertical: 6,
    gap: 8,
  },
  loadingText: { fontSize: 13, color: '#6b7280' },

  // Input Bar
  inputBar: {
    flexDirection: 'row',
    alignItems: 'flex-end',
    paddingHorizontal: 10,
    paddingTop: 8,
    backgroundColor: '#fff',
    borderTopWidth: 1,
    borderTopColor: '#e5e7eb',
    gap: 6,
  },
  iconBtn: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: '#f3f4f6',
    alignItems: 'center',
    justifyContent: 'center',
  },
  iconBtnText: { fontSize: 20 },
  textInput: {
    flex: 1,
    backgroundColor: '#f3f4f6',
    borderRadius: 22,
    paddingHorizontal: 16,
    paddingTop: 10,
    paddingBottom: 10,
    fontSize: 15,
    maxHeight: 100,
    color: '#1f2937',
  },
  sendBtn: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: '#16a34a',
    alignItems: 'center',
    justifyContent: 'center',
  },
  sendBtnDisabled: { backgroundColor: '#d1d5db' },
  sendIcon: { color: '#fff', fontSize: 20, marginLeft: 2 },
});
