/**
 * i18n.h - The words of the overlay menu in every language it speaks.
 *
 * To add a language: add it to Language, give it a name in LanguageName(), and add a column to
 * kTranslations. A missing entry shows the English one, so a half finished translation is still
 * readable. If the language needs glyphs the menu's fonts do not have, add a font that does in
 * renderer/imgui_menu.cpp (loadFonts).
 *
 * Source files are UTF-8, so the translations are written as they read.
 */
#ifndef AIMBUDDY_I18N_H
#define AIMBUDDY_I18N_H

#include <atomic>

// AIMBUDDY_VERSION is injected by the Gradle CMake configuration (see app/build.gradle).
// The fallback keeps standalone IDE indexing happy.
#ifndef AIMBUDDY_VERSION
#define AIMBUDDY_VERSION "0.0.0-dev"
#endif

namespace aimbuddy::i18n {

enum class Language : int {
    English = 0,
    Chinese = 1,
    Russian = 2,
    Count = 3,
};

inline std::atomic<int> g_currentLanguage{static_cast<int>(Language::English)};

inline void SetLanguage(int language) {
    if (language >= 0 && language < static_cast<int>(Language::Count)) {
        g_currentLanguage.store(language, std::memory_order_relaxed);
    }
}

inline int GetLanguage() { return g_currentLanguage.load(std::memory_order_relaxed); }

/// A language's own name, for the language picker.
inline const char* LanguageName(int language) {
    switch (static_cast<Language>(language)) {
        case Language::Chinese: return "中文";
        case Language::Russian: return "Русский";
        default: return "English";
    }
}

enum class Key : int {
    // Window and tabs
    AppTitle,
    TabVisuals,
    TabAim,
    TabInfo,
    Close,
    StopService,

    // Visuals tab
    ShowLabels,
    ShowSnapLine,
    SnapLineFrom,
    SnapLineCrosshair,
    SnapLineTop,
    SnapLineBottom,
    ShowAimPoint,
    ShowDetectionArea,
    ShowAimReach,
    ShowCount,
    ShowPerformance,
    Processor,
    ProcessorAuto,
    ProcessorNow,
    ProcessorHint,
    BoxColor,
    BoxThickness,
    Confidence,
    DetectionZone,
    ShowAnchor,
    AnchorOpacity,
    StreamerMode,
    StreamerModeHint,
    Language,

    // Aim tab
    AssistEnable,
    HelperOff,
    HelperIdle,
    HelperWaiting,
    HelperActive,
    ReasonNoTouchscreen,
    ReasonDenied,
    ReasonVirtualDenied,
    ReasonGrab,
    ReasonHeartbeat,
    ReasonEscape,
    AimZone,
    ZoneHead,
    ZoneChest,
    ZoneCentre,
    AimStrength,
    AimRadius,
    AimPriority,
    PriorityNearest,
    PriorityLargest,
    PriorityCertain,
    AimAfterLanding,
    AfterKeepFollowing,
    AfterOneCorrection,
    AimSwitching,
    SwitchSticky,
    SwitchBalanced,
    SwitchQuick,
    RecoilControl,
    RecoilControlScoped,
    RecoilHint,
    RecoilAutoLearn,
    RecoilAutoLearnHint,
    ScopeTitle,
    ScopeHint,
    MoveScopeButton,
    ScopeEditorHint,
    ForgetScopeButton,
    ScopeMode,
    ScopeModeTap,
    ScopeModeHold,
    ScopeProfile,
    ScopeShared,
    ScopeDot,
    ScopeAuto,
    ScopeTeach,
    ScopeTeachHint,
    ScopeWait,
    ScopeFailed,
    ScopeSaved,
    ScopeForget,
    CalibrationTitle,
    CalibrationHint,
    CameraSensitivity,
    ResponseDelay,
    InvertVertical,
    TouchAreaTitle,
    TouchAreaHint,
    AnchorX,
    AnchorY,
    AnchorSize,
    ResetTouchArea,
    MoveTouchArea,
    FineTune,
    ZoneEditorHint,
    Done,
    ExclusionTitle,
    ExclusionHint,
    ExclusionEnable,
    ExclusionSet,
    ExclusionClear,
    ExclusionEditorHint,
    NotInStreamerMode,

    // Colour detection
    DetectColour,
    ColourNotLearned,
    ColourLearned,
    LearnColour,
    LearnColourHint,
    PickTheColour,
    Cancel,
    LearnFound,
    LearnNotFound,
    ColourTolerance,
    ColourMinHeight,

    // Info tab
    InfoTitle,
    InfoVersion,
    InfoOverlayFps,
    InfoDetectionsPerSecond,
    InfoDelay,
    InfoTargets,
    InfoScreen,
    InfoThermal,
    InfoThermalCool,
    InfoThermalWarm,
    InfoThermalHot,
    InfoLockLosses,
    InfoLockReacquired,
    InfoTip,
    ResetAllSettings,
    ResetAllConfirm,

    // Trigger bot
    TriggerTitle,
    TriggerEnable,
    TriggerHint,
    TriggerMode,
    TriggerModeHold,
    TriggerModeBurst,
    TriggerModeTap,
    MoveFirePoint,
    ResetFirePoint,
    FireX,
    FireY,
    FireEditorHint,

    Count,
};

// Rows are keys, columns are languages: kTranslations[key][language].
inline const char* kTranslations[static_cast<int>(Key::Count)][static_cast<int>(Language::Count)] = {
    // English | 中文 | Русский
    /* AppTitle */             {"AimBuddy v" AIMBUDDY_VERSION, "AimBuddy v" AIMBUDDY_VERSION, "AimBuddy v" AIMBUDDY_VERSION},
    /* TabVisuals */           {"Visuals", "视觉", "Визуал"},
    /* TabAim */               {"Aim assist", "瞄准辅助", "Помощь"},
    /* TabInfo */              {"Info", "信息", "Инфо"},
    /* Close */                {"Close", "关闭", "Закрыть"},
    /* StopService */          {"Stop AimBuddy", "停止 AimBuddy", "Остановить AimBuddy"},

    /* ShowLabels */           {"Confidence labels", "置信度标签", "Метки уверенности"},
    /* ShowSnapLine */         {"Line to nearest target", "指向最近目标的连线", "Линия к ближайшей цели"},
    /* SnapLineFrom */         {"Line starts at", "连线起点", "Начало линии"},
    /* SnapLineCrosshair */    {"Crosshair", "准星", "Прицел"},
    /* SnapLineTop */          {"Top", "顶部", "Сверху"},
    /* SnapLineBottom */       {"Bottom", "底部", "Снизу"},
    /* ShowAimPoint */         {"Aim point marker", "瞄准点标记", "Метка точки прицела"},
    /* ShowDetectionArea */    {"Detection area outline", "检测区域轮廓", "Контур области обнаружения"},
    /* ShowAimReach */         {"Aim reach circle", "瞄准范围圈", "Круг дальности прицеливания"},
    /* ShowCount */            {"Target count", "目标数量", "Число целей"},
    /* ShowPerformance */      {"Performance readout", "性能信息", "Показатели работы"},
    /* Processor */            {"Detection runs on", "检测运行在", "Где работает модель"},
    /* ProcessorAuto */        {"Auto", "自动", "Авто"},
    /* ProcessorNow */         {"Now", "现在", "Сейчас"},
    /* ProcessorHint */        {"Auto uses the faster one. Tap to switch any time, even in a match.",
                                "自动：选用快的一个。游戏中可随时切换。",
                                "Авто выбирает более быстрый. Переключается одним касанием, даже в бою."},
    /* BoxColor */             {"Box colour", "框颜色", "Цвет рамки"},
    /* BoxThickness */         {"Box thickness", "框线宽", "Толщина рамки"},
    /* Confidence */           {"Detection confidence", "检测置信度", "Порог уверенности"},
    /* DetectionZone */        {"Detection zone", "检测区域", "Зона обнаружения"},
    /* ShowAnchor */           {"Show touch area", "显示触控区域", "Показать зону касания"},
    /* AnchorOpacity */        {"Touch area opacity", "触控区域透明度", "Прозрачность зоны"},
    /* StreamerMode */         {"Streamer mode", "主播模式", "Режим стримера"},
    /* StreamerModeHint */     {"Nothing is drawn over the game, and the button turns invisible. The menu stays out of recordings: they show a black panel where it is.",
                                "不会在游戏画面上绘制任何内容，按钮会变为透明。菜单不会出现在录屏中，录屏里该位置显示为黑色面板。",
                                "Поверх игры ничего не рисуется, а кнопка становится невидимой. Меню не попадает в записи: на его месте в записи видна чёрная панель."},
    /* Language */             {"Language", "语言", "Язык"},

    /* AssistEnable */         {"Enable aim assist", "启用瞄准辅助", "Включить помощь"},
    /* HelperOff */            {"Touch helper: not running", "触控助手：未运行", "Помощник: не запущен"},
    /* HelperIdle */           {"Touch helper: ready", "触控助手：就绪", "Помощник: готов"},
    /* HelperWaiting */        {"Lift your fingers off the screen to start", "请抬起手指以开始", "Уберите пальцы с экрана, чтобы начать"},
    /* HelperActive */         {"Touch helper: active", "触控助手：已启用", "Помощник: активен"},
    /* ReasonNoTouchscreen */  {"No touchscreen was found", "未找到触摸屏", "Сенсорный экран не найден"},
    /* ReasonDenied */         {"No permission to read the touchscreen", "没有读取触摸屏的权限", "Нет доступа к сенсорному экрану"},
    /* ReasonVirtualDenied */  {"A virtual touchscreen could not be created", "无法创建虚拟触摸屏", "Не удалось создать виртуальный экран"},
    /* ReasonGrab */           {"Another program holds the touchscreen", "触摸屏被其他程序占用", "Экран занят другой программой"},
    /* ReasonHeartbeat */      {"The touch helper stopped answering", "触控助手无响应", "Помощник перестал отвечать"},
    /* ReasonEscape */         {"Stopped with the volume keys", "已通过音量键停止", "Остановлено кнопками громкости"},
    /* AimZone */              {"Aim at", "瞄准部位", "Цель"},
    /* ZoneHead */             {"Head", "头部", "Голова"},
    /* ZoneChest */            {"Chest", "胸部", "Грудь"},
    /* ZoneCentre */           {"Centre", "中心", "Центр"},
    /* AimStrength */          {"Strength", "强度", "Сила"},
    /* AimRadius */            {"Target radius", "目标范围", "Радиус целей"},
    /* AimPriority */          {"Pick target by", "选择目标", "Выбор цели"},
    /* PriorityNearest */      {"Closest to crosshair", "最靠近准星", "Ближе к прицелу"},
    /* PriorityLargest */      {"Biggest on screen", "屏幕上最大", "Самая крупная"},
    /* PriorityCertain */      {"Most certain", "最可信", "Самая уверенная"},
    /* AimAfterLanding */      {"Once on target", "到达目标后", "После наведения"},
    /* AfterKeepFollowing */   {"Keep following", "持续跟随", "Следить"},
    /* AfterOneCorrection */   {"One correction", "只修正一次", "Один раз"},
    /* AimSwitching */         {"Switching targets", "切换目标", "Смена цели"},
    /* SwitchSticky */         {"Sticky", "稳定", "Держать"},
    /* SwitchBalanced */       {"Balanced", "均衡", "Баланс"},
    /* SwitchQuick */          {"Quick", "快速", "Быстро"},
    /* RecoilControl */        {"Recoil control", "后坐力控制", "Контроль отдачи"},
    /* RecoilControlScoped */  {"Recoil control, scoped", "瞄准镜后坐力控制", "Контроль отдачи в прицеле"},
    /* RecoilHint */           {"Pulls down only while you hold the fire button. Move the fire button on screen first.",
                                "只在按住开火按钮时。请先在屏幕上移动开火按钮。",
                                "Тянет вниз только пока вы держите кнопку огня. Сначала переместите кнопку огня на экране."},
    /* RecoilAutoLearn */      {"Learn recoil from my sprays", "自动学习后坐力", "Учиться отдаче по очередям"},
    /* RecoilAutoLearnHint */  {"While you fire on a target, both recoil values are adjusted from where the target sits. A value you set by hand becomes the new starting point.",
                                "开火时按目标位置自动调整两个后坐力值。你手动设置的值会成为新的起点。",
                                "Пока вы стреляете по цели, оба значения отдачи подстраиваются по тому, где оказывается цель. Значение, выставленное вручную, становится новой отправной точкой."},
    /* ScopeTitle */           {"Scope", "瞄准镜", "Прицел"},
    /* ScopeHint */            {"Place your scope button, and the assist knows you are scoped the moment you press it, for every sight, red dot included.",
                                "移动瞄准镜按钮后，按下它时开镜。",
                                "Отметьте кнопку прицела, и помощник узнает о прицеливании в момент нажатия, для любого прицела, включая коллиматор."},
    /* MoveScopeButton */      {"Move the scope button on screen", "在屏幕上移动瞄准镜按钮", "Переместить кнопку прицела на экране"},
    /* ScopeEditorHint */      {"Drag the marker onto the scope button.", "把标记移到瞄准镜按钮上。", "Перетащите метку на кнопку прицела."},
    /* ForgetScopeButton */    {"Don't use", "不用", "Не использовать"},
    /* ScopeMode */            {"Scope button", "瞄准镜按钮", "Кнопка прицела"},
    /* ScopeModeTap */         {"Tap", "点按", "Нажатие"},
    /* ScopeModeHold */        {"Hold", "按住", "Удержание"},
    /* ScopeProfile */         {"Scope profile", "瞄准镜校准", "Профиль прицела"},
    /* ScopeShared */          {"Shared", "通用", "Общий"},
    /* ScopeDot */             {"Red dot / Holo / Iron / Canted", "1x", "Коллиматор / Голо / Механика / Боковой"},
    /* ScopeAuto */            {"Recognize learned sights", "自动选择已学习的瞄准镜", "Определять изученные прицелы"},
    /* ScopeTeach */           {"Learn this sight", "学习瞄准镜", "Изучить прицел"},
    /* ScopeTeachHint */       {"Open this sight within 3 seconds and keep it open for 2 more. Pan slightly.", "3 秒内开镜，再开镜 2 秒，移动视角。", "Откройте прицел за 3 с и удерживайте ещё 2 с. Слегка поверните камеру."},
    /* ScopeWait */            {"Keep the sight open", "开镜中", "Держите прицел открытым"},
    /* ScopeFailed */          {"No stable match. Try again.", "未学会，请再学习。", "Нет устойчивого совпадения. Повторите."},
    /* ScopeSaved */           {"Sight learned", "已学习", "Прицел изучен"},
    /* ScopeForget */          {"Forget this sight", "不用瞄准镜", "Забыть прицел"},
    /* CalibrationTitle */     {"Game calibration", "游戏校准", "Калибровка игры"},
    /* CalibrationHint */      {"These two numbers describe how your game reacts to a finger. A wrong value makes the aim swing past the target or crawl.",
                                "这两个数值描述游戏对手指的反应。数值不准会使准星冲过目标或移动缓慢。",
                                "Эти два числа описывают, как игра реагирует на палец. Неверные значения заставляют прицел перелетать цель или ползти."},
    /* CameraSensitivity */    {"Camera sensitivity", "视角灵敏度", "Чувствительность камеры"},
    /* ResponseDelay */        {"Response delay", "响应延迟", "Задержка отклика"},
    /* InvertVertical */       {"Invert vertical", "反转垂直方向", "Инвертировать вертикаль"},
    /* TouchAreaTitle */       {"Touch area", "触控区域", "Зона касания"},
    /* TouchAreaHint */        {"AimBuddy's finger touches the screen inside this circle. Keep the circle on an empty part of the screen that you swipe to look around. Over a button such as fire or scope, the finger presses it, and the gun fires by itself.",
                                "AimBuddy 的手指在这个圆圈内触摸屏幕。请把圆圈放在你滑动转视角的空白区域。如果圆圈盖住开火或开镜等按钮，手指会按下它，枪就会自己开火。",
                                "Палец AimBuddy касается экрана внутри этого круга. Держите круг на пустом месте экрана, где вы проводите пальцем, чтобы осмотреться. Над кнопкой, например огня или прицела, палец нажимает её, и оружие стреляет само."},
    /* AnchorX */              {"Position across", "水平位置", "Позиция по горизонтали"},
    /* AnchorY */              {"Position down", "垂直位置", "Позиция по вертикали"},
    /* AnchorSize */           {"Size", "大小", "Размер"},
    /* ResetTouchArea */       {"Reset touch area", "重置触控区域", "Сбросить зону касания"},
    /* MoveTouchArea */        {"Move or resize on screen", "在屏幕上移动或调整大小", "Переместить или изменить размер на экране"},
    /* FineTune */             {"Fine tune", "微调", "Точная настройка"},
    /* ZoneEditorHint */       {"Drag the circle to move it. Drag the dot to resize it.",
                                "拖动圆圈来移动，拖动圆点来调整大小。",
                                "Перетащите круг, чтобы переместить. Перетащите точку, чтобы изменить размер."},
    /* Done */                 {"Done", "完成", "Готово"},
    /* ExclusionTitle */       {"Exclusion zone", "不检测区域", "Зона исключения"},
    /* ExclusionHint */        {"Detections whose box centre sits inside the marked area are ignored. Draw it low on the screen, where your own character stands — a zone over the crosshair also hides a real enemy once the aim centres on them.",
                                "框的中心在标记区域内的目标不会被检测。请把它画在屏幕下方你自己角色所在的位置。如果画在准星上，准星对准的敌人会不被检测。",
                                "Обнаружения, центр рамки которых попадает в отмеченную область, игнорируются. Рисуйте её внизу экрана, где стоит ваш персонаж: зона поверх прицела скроет и настоящего противника, когда прицел наведётся на него."},
    /* ExclusionEnable */      {"Ignore a marked area", "不检测标记区域", "Игнорировать отмеченную область"},
    /* ExclusionSet */         {"Draw exclusion zone", "画出不检测区域", "Нарисовать зону исключения"},
    /* ExclusionClear */       {"Clear zone", "取消区域", "Очистить зону"},
    /* ExclusionEditorHint */  {"Drag with one finger to draw the rectangle. Anything whose box centre sits inside it is ignored. Draw it low, where your own character stands.",
                                "用一个手指拖动画出方框。中心在方框内的目标不会被检测。请画在下方你自己角色所在的位置。",
                                "Проведите одним пальцем, чтобы нарисовать прямоугольник. Всё, чей центр рамки внутри него, игнорируется. Рисуйте внизу, где стоит ваш персонаж."},
    /* NotInStreamerMode */    {"Not available in streamer mode, which draws nothing over the game. Turn it off to use this.",
                                "主播模式不会在游戏画面上绘制任何内容，所以这里不可用。关闭主播模式后即可使用。",
                                "Недоступно в режиме стримера: он ничего не рисует поверх игры. Отключите его, чтобы пользоваться этим."},

    /* DetectColour */         {"Colour detection", "颜色检测", "Поиск по цвету"},
    /* ColourNotLearned */     {"No colour learned yet", "尚未学习颜色", "Цвет ещё не выбран"},
    /* ColourLearned */        {"Colour learned", "已学习颜色", "Цвет выбран"},
    /* LearnColour */          {"Learn colour", "学习颜色", "Запомнить цвет"},
    /* LearnColourHint */      {"Press the button, then tap the colour you want inside the blue square, such as an enemy's outline. The menu closes while you pick.",
                                "点击按钮后，在蓝色方框内点按想要的颜色，例如敌人的轮廓。选取时菜单会关闭。",
                                "Нажмите кнопку, затем коснитесь нужного цвета внутри синего квадрата, например контура противника. Меню закроется на время выбора."},
    /* PickTheColour */        {"Tap the colour inside the blue square", "在蓝色方框内点按该颜色", "Коснитесь цвета внутри синего квадрата"},
    /* Cancel */               {"Cancel", "取消", "Отмена"},
    /* LearnFound */           {"Colour learned", "已学习颜色", "Цвет запомнен"},
    /* LearnNotFound */        {"No vivid colour there", "那里没有鲜艳的颜色", "Там нет яркого цвета"},
    /* ColourTolerance */      {"Colour tolerance", "颜色容差", "Допуск цвета"},
    /* ColourMinHeight */      {"Smallest target", "最小目标", "Наименьшая цель"},

    /* InfoTitle */            {"AimBuddy (open source)", "AimBuddy(开源)", "AimBuddy (открытый код)"},
    /* InfoVersion */          {"Version: " AIMBUDDY_VERSION, "版本：" AIMBUDDY_VERSION, "Версия: " AIMBUDDY_VERSION},
    /* InfoOverlayFps */       {"Overlay frames per second", "悬浮层帧率", "Кадров оверлея в секунду"},
    /* InfoDetectionsPerSecond */ {"Detections per second", "每秒检测次数", "Обнаружений в секунду"},
    /* InfoDelay */            {"Delay from screen to result", "画面到结果的延迟", "Задержка от экрана до результата"},
    /* InfoTargets */          {"Targets in view", "视野内目标", "Целей в поле зрения"},
    /* InfoScreen */           {"Screen", "屏幕", "Экран"},
    /* InfoThermal */          {"Phone temperature", "手机温度", "Температура телефона"},
    /* InfoThermalCool */      {"Cool — full speed", "正常 — 全速", "Нормальная — полная скорость"},
    /* InfoThermalWarm */      {"Warm — at most 30 detections a second", "发热 — 每秒最多检测 30 次", "Тёплый — не более 30 обнаружений в секунду"},
    /* InfoThermalHot */       {"Hot — at most 15 detections a second", "过热 — 每秒最多检测 15 次", "Горячий — не более 15 обнаружений в секунду"},
    /* InfoLockLosses */       {"Locks lost", "丢失锁定", "Потеряно захватов"},
    /* InfoLockReacquired */   {"re-acquired", "重新捕获", "восстановлено"},
    /* InfoTip */              {"Tip: start with the defaults, then change one setting at a time.",
                                "提示：先使用默认设置，再逐项调整。",
                                "Совет: начните с настроек по умолчанию и меняйте по одной."},
    /* ResetAllSettings */     {"Reset all settings", "重置所有设置", "Сбросить все настройки"},
    /* ResetAllConfirm */      {"Tap again to reset", "再次点击以重置", "Нажмите ещё раз для сброса"},

    /* TriggerTitle */         {"Trigger bot", "自动开火", "Автострельба"},
    /* TriggerEnable */        {"Fire automatically", "启用自动开火", "Стрелять автоматически"},
    /* TriggerHint */          {"Fires by itself once the crosshair has stayed on a target. Off by default, and off again every time the app starts. Auto-fire is the easiest feature for a game to notice.",
                               "准星在目标上停留片刻后自动开火。默认关闭，每次启动都需重新开启。自动开火最容易被游戏发现。",
                               "Стреляет само, когда прицел задержался на цели. По умолчанию выключено и выключается при каждом запуске. Автострельбу игре заметить проще всего."},
    /* TriggerMode */          {"Fire mode", "开火方式", "Режим стрельбы"},
    /* TriggerModeHold */      {"Hold to fire", "按住开火", "Удерживать огонь"},
    /* TriggerModeBurst */     {"Bursts", "点射", "Очереди"},
    /* TriggerModeTap */       {"Single taps", "单发", "Одиночные"},
    /* MoveFirePoint */        {"Move the fire button on screen", "在屏幕上移动开火按钮", "Переместить кнопку огня на экране"},
    /* ResetFirePoint */       {"Reset fire button", "重置开火按钮", "Сбросить кнопку огня"},
    /* FireX */                {"Fire button across", "开火按钮水平位置", "Кнопка огня по горизонтали"},
    /* FireY */                {"Fire button down", "开火按钮垂直位置", "Кнопка огня по вертикали"},
    /* FireEditorHint */       {"Drag the marker onto the fire button. While auto-fire is on, a finger will press that spot.",
                               "把标记拖到开火按钮上。自动开火时，手指会按住这个位置。",
                               "Перетащите маркер на кнопку огня. При автострельбе палец будет удерживать это место."},
};

/// The text for a key in the current language; English when that language has none.
inline const char* T(Key key) {
    int language = GetLanguage();
    if (language < 0 || language >= static_cast<int>(Language::Count)) {
        language = 0;
    }
    const int index = static_cast<int>(key);
    if (index < 0 || index >= static_cast<int>(Key::Count)) {
        return "";
    }
    const char* text = kTranslations[index][language];
    if (text == nullptr || *text == '\0') {
        text = kTranslations[index][0];
    }
    return text != nullptr ? text : "";
}

}  // namespace aimbuddy::i18n

#endif  // AIMBUDDY_I18N_H
