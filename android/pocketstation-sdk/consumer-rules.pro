# Keep the JNI entry points: R8 cannot see native references by name.
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class org.pocketstation.sdk.NativeBridge { *; }
-keep class org.pocketstation.sdk.PocketStationService { *; }
-keep class org.pocketstation.sdk.PocketStationException { *; }
