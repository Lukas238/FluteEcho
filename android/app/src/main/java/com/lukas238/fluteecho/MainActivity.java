package com.lukas238.fluteecho;

import android.os.Bundle;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(MediaControlPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
