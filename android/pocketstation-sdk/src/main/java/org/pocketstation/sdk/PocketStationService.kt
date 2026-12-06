package org.pocketstation.sdk

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Foreground service that keeps inference or worker serving alive while the app
 * is not in front.
 *
 * It holds one partial wake lock and a data-sync notification. It never
 * restarts itself (`START_NOT_STICKY`): after a process death the app must
 * explicitly start again, so networking and native inference are never
 * resurrected silently.
 */
class PocketStationService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private val handler = Handler(Looper.getMainLooper())
    private val renewWakeLock = object : Runnable {
        override fun run() {
            wakeLock?.acquire(WAKE_LOCK_SLICE_MS)
            handler.postDelayed(this, WAKE_LOCK_SLICE_MS / 2)
        }
    }

    override fun onCreate() {
        super.onCreate()
        ensureChannel(this)
        val power = getSystemService(PowerManager::class.java)
        wakeLock = power?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG)?.apply {
            setReferenceCounted(false)
            acquire(WAKE_LOCK_SLICE_MS)
        }
        // A timed acquire expires silently, which would let a long decode be
        // suspended. Renew while the service is alive; onDestroy cancels it.
        handler.postDelayed(renewWakeLock, WAKE_LOCK_SLICE_MS / 2)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val text = intent?.getStringExtra(EXTRA_TEXT) ?: "Pocket Station is active"
        val notification = buildNotification(this, text)
        runCatching {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
        }.onFailure {
            stopSelf()
            return START_NOT_STICKY
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        handler.removeCallbacks(renewWakeLock)
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        const val CHANNEL_ID = "pocketstation.runtime"
        const val NOTIFICATION_ID = 0x50A1
        private const val EXTRA_TEXT = "text"
        private const val WAKE_LOCK_TAG = "pocketstation:inference"
        private const val WAKE_LOCK_SLICE_MS = 30L * 60L * 1000L

        fun ensureChannel(context: Context) {
            val manager = context.getSystemService(NotificationManager::class.java) ?: return
            if (manager.getNotificationChannel(CHANNEL_ID) == null) {
                val channel = NotificationChannel(
                    CHANNEL_ID,
                    "Pocket Station",
                    NotificationManager.IMPORTANCE_LOW,
                ).apply {
                    description = "Keeps local model serving and inference running."
                    setShowBadge(false)
                }
                manager.createNotificationChannel(channel)
            }
        }

        fun buildNotification(context: Context, text: String): Notification {
            val launch = context.packageManager.getLaunchIntentForPackage(context.packageName)
            val pending = launch?.let {
                PendingIntent.getActivity(
                    context,
                    0,
                    it,
                    PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
                )
            }
            return NotificationCompat.Builder(context, CHANNEL_ID)
                .setSmallIcon(android.R.drawable.stat_notify_sync)
                .setContentTitle("Pocket Station")
                .setContentText(text)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setPriority(NotificationCompat.PRIORITY_LOW)
                .apply { if (pending != null) setContentIntent(pending) }
                .build()
        }

        /** Start or update the foreground service. Call from a visible activity. */
        fun start(context: Context, text: String) {
            val intent = Intent(context, PocketStationService::class.java).putExtra(EXTRA_TEXT, text)
            try {
                ContextCompat.startForegroundService(context, intent)
            } catch (error: RuntimeException) {
                throw PocketStationException(
                    "Android refused to start the foreground service. Start Pocket Station " +
                        "from a visible activity and check the notification permission.",
                    error,
                )
            }
        }

        fun update(context: Context, text: String) {
            runCatching {
                ensureChannel(context)
                NotificationManagerCompat.from(context)
                    .notify(NOTIFICATION_ID, buildNotification(context, text))
            }
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, PocketStationService::class.java)) }
        }
    }
}
