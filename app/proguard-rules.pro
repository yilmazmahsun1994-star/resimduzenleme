# Yerel koddan adıyla erişilenler
-keep class com.heifbirlestirici.Engine { *; }
-keep class com.heifbirlestirici.EngineException { <init>(int, java.lang.String); }
-keep interface com.heifbirlestirici.Engine$Progress { *; }
-keepclasseswithmembernames class com.heifbirlestirici.Stitch { native <methods>; }
