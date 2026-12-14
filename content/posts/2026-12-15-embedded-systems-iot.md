---
title: "Embedded Systems and IoT Explained: Microcontrollers, Sensors, Protocols and Real-Time Design"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Embedded Systems"
category: "Embedded Systems"
series: "Embedded Systems"
excerpt: "What makes a system embedded, how microcontrollers read sensors and drive actuators, and how IoT devices connect, communicate and stay reliable in the real world."
seo_title: "Embedded Systems and IoT Explained — LearnWithAbid"
seo_description: "Embedded systems and IoT explained: microcontrollers, GPIO, ADC, PWM, I2C, SPI, UART, MQTT, real-time interrupts, power, security and common design mistakes."
tags: "Embedded Systems, IoT, Microcontroller, Arduino, ESP32, MQTT, Sensors, Real-Time Systems"
cover: "/assets/images/embedded-iot-cover.webp"
cover_credit: "Photo: DavesCodeMusings, CC0, via Wikimedia Commons (cropped and resized)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:ESP32-C3_with_Traffic_Light_Module_from_Above.jpg"
cover_license: "CC0 1.0"
cover_alt: "ESP32-C3 microcontroller board on a breadboard wired to an LED traffic light module"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "এমবেডেড সিস্টেম ও IoT ব্যাখ্যা: মাইক্রোকন্ট্রোলার, সেন্সর, প্রোটোকল ও রিয়েল-টাইম নকশা"
excerpt_bn: "কোন সিস্টেমকে এমবেডেড বলা হয়, মাইক্রোকন্ট্রোলার কীভাবে সেন্সর পড়ে ও অ্যাকচুয়েটর চালায়, আর IoT ডিভাইস কীভাবে সংযুক্ত, যোগাযোগক্ষম ও নির্ভরযোগ্য থাকে।"
---
Your washing machine knows when the drum is unbalanced. A traffic light changes on schedule even if nobody is watching. A soil sensor in a field can decide that a crop needs water and switch on a pump before a farmer wakes up. None of these devices looks like a computer, yet each one is quietly running software. That is the world of **embedded systems**: computers built into other machines to do one dedicated job. Add a network connection so those machines can report, receive commands and cooperate, and you get the **Internet of Things (IoT)**.

The difference from a laptop is purpose, not size. A laptop is general-purpose, has gigabytes of memory, and if it freezes you restart it. An embedded system is special-purpose: its program, called firmware, is fixed in advance, its memory may be kilobytes, and failure can mean a flooded field or a spoiled vaccine fridge. Hence the obsession with timing deadlines, electrical signals, power budgets and network failure.

## Anatomy of an embedded system

Most embedded systems share the same skeleton. A **microcontroller (MCU)** sits at the centre: a single chip containing a processor, flash memory for the program, RAM for working data, and input/output peripherals. Popular examples include the ATmega328P in the classic Arduino Uno, the ESP32 with built-in Wi-Fi and Bluetooth, and the STM32 family used widely in industry. Around the MCU sit **sensors**, which turn physical quantities into electrical signals — temperature, humidity, light, distance, motion, soil moisture — and **actuators**, which do the opposite: motors, relays, pumps, buzzers, LEDs and displays that act on the world.

Between chip and world sits signal conditioning that makes signals safe and readable. A 5-volt sensor output will damage a 3.3-volt ESP32 pin, and a one-ampere motor will destroy a pin rated for twenty milliamperes — hence relays and transistor drivers. Often the code is correct, but the hardware cannot deliver what it asks.

![Diagram of an embedded IoT system: sensors feed a microcontroller, which drives actuators locally and exchanges data with a gateway, cloud service and user application](/assets/images/embedded-iot-diagram.svg)

*Figure: The sense–decide–act loop inside the device, with IoT connectivity layered on top for reporting and remote control.*
*Source: Original diagram for LearnWithAbid.*

## Talking to hardware: GPIO, ADC, PWM and buses

An MCU communicates with its surroundings through a handful of mechanisms, and choosing the right one is half of embedded design.

| Mechanism | What it does | Typical use |
|---|---|---|
| GPIO | Digital pin read as 0/1 or driven high/low | Buttons, LEDs, relay control |
| ADC | Converts an analogue voltage into a number | Soil moisture, light, potentiometers |
| PWM | Rapid on/off switching; duty cycle sets average power | Motor speed, LED brightness, servo position |
| UART | Simple two-wire serial link | GPS modules, debug consoles |
| I2C | Two-wire bus, many addressed devices | Temperature, pressure and display modules |
| SPI | Faster four-wire bus, one select line per device | SD cards, fast displays, flash memory |

A digital pin only knows "high" or "low", so continuous quantities need conversion. An **analogue-to-digital converter (ADC)** samples a voltage and returns a number — 0 to 1023 for 10-bit, 0 to 4095 for 12-bit. If a sensor's useful range occupies only a small slice of that range, real changes vanish into noise. Conversely, **pulse-width modulation (PWM)** fakes an analogue output by switching a pin thousands of times per second; the duty cycle, the fraction of time on, sets average power.

For smarter peripherals, buses beat individual wires. **I2C** lets many addressed sensors share two wires at moderate speed; **SPI** trades more wires for much higher speed; **UART**, just transmit and receive lines, remains the workhorse for GPS and debugging. Forgetting I2C's required pull-up resistors is a classic beginner trap: the code "finds nothing" for hours.

## Real time: polling, interrupts and deadlines

Embedded software lives under deadlines. A heart monitor, a motor controller or an anti-lock brake must respond within a guaranteed time, not merely quickly on average. Systems where a missed deadline is a failure are called **real-time systems**; "hard" real-time means the deadline is absolute, "soft" means occasional lateness degrades quality but is survivable.

The simplest structure is **polling**: loop forever, check inputs, act, repeat. It suits slow tasks like reading temperature every second, but while the loop updates a display, a button press can be missed entirely.

**Interrupts** let hardware pause the main program the instant an event occurs — a button press, or a timer tick every millisecond. Handlers must be short: set a flag, record a value, return, and do slow work in the main loop. Long handlers block other interrupts and cause the missed deadlines they were meant to prevent. Beyond a few tasks, a **real-time operating system (RTOS)** such as FreeRTOS schedules by priority, so urgent motor control pre-empts screen refresh.

## From embedded to IoT: layers and protocols

Picture four layers. The **device layer** senses and acts. The **connectivity layer** moves data — Wi-Fi, Bluetooth Low Energy, long-range low-power LoRa, or cellular. The cloud **platform layer** stores data and runs rules. The **application layer** is the dashboard or phone alert. Good design keeps the device useful when upper layers fail: an irrigation controller should still water if Wi-Fi drops, then sync logs later.

Protocol choice follows constraints. **HTTP** works everywhere but is heavy for a battery sensor waking every ten minutes. **MQTT**, the dominant IoT protocol, uses lightweight publish–subscribe messaging: devices publish to topics such as `farm/field1/moisture`, subscribers receive them via a broker, and last-will notifications report when a device goes offline. **CoAP** offers similar lightness over UDP. IoT traffic is tiny messages from devices that mostly sleep — the opposite of web browsing.

Try adjusting the sensor reading, threshold and reporting interval to see how an IoT controller decides and communicates:

{{sim:embedded-iot}}

## A worked example: smart irrigation

Consider a controller that waters when soil is dry. A capacitive moisture sensor feeds an ESP32 ADC pin. Every minute the firmware averages readings to reject noise, converts them to a percentage using dry/wet calibration points, and compares with a threshold. If dry and the pump has not run recently, it drives a relay — through a transistor, never directly — for a fixed duration, then re-measures. Readings go out over MQTT to a dashboard, with a phone alert if the tank is empty.

```cpp
const int MOISTURE_PIN = 34;
const int RELAY_PIN = 26;
const int DRY_THRESHOLD = 35;      // percent
unsigned long lastWatered = 0;

void loop() {
  int raw = averageAnalogRead(MOISTURE_PIN, 16);
  int moisture = map(raw, 3200, 1400, 0, 100);  // dry..wet calibration
  publishReading("farm/field1/moisture", moisture);

  bool cooldownOver = millis() - lastWatered > 3600000UL;  // 1 hour
  if (moisture < DRY_THRESHOLD && cooldownOver) {
    digitalWrite(RELAY_PIN, HIGH);
    delay(60000);                    // water for one minute
    digitalWrite(RELAY_PIN, LOW);
    lastWatered = millis();
  }
  delay(60000);                      // check again in a minute
}
```

Even this sketch hides real engineering: calibration, noise averaging, a cooldown so a faulty sensor cannot flood the field, and maximum pump runtime. It never lets a cloud command hold the pump on indefinitely — local safety limits override remote instructions, always. Deciding close to the data also appears in [federated learning](/posts/federated-learning-guide.html) and in small on-device models like [logistic regression](/posts/logistic-regression.html).

## Power, reliability and security

On batteries or small solar panels, power is a design input. Duty cycling — wake, measure, transmit, deep-sleep — spends 99 percent of life drawing microamps. Radio transmission costs most, so one batched message beats ten small ones, and LoRa's infrequent packets can stretch a battery to years.

Reliability means assuming failure. A **watchdog timer** resets a hung chip; brown-out detection prevents corrupted writes when voltage sags; firmware updates must be atomic, booting the old version if power dies mid-update; and data should be buffered with timestamps while the network is down, not dropped.

Security is where IoT earned its bad reputation: default passwords and unpatched devices became botnet fodder. The fixes are known — unique credentials, TLS-encrypted MQTT, signed updates, unused services disabled. A device may sit in a field for a decade; design as if it will be attacked.

## Common mistakes

**Blocking everything with long delays.** A `delay(60000)` freezes buttons, network keep-alives and safety checks. Prefer timer-based scheduling or an RTOS so the device stays responsive.

**Trusting a single sensor reading.** Noise, loose wires and dying sensors produce wild values. Average, range-check, and treat impossible readings as faults, not facts.

**Driving loads directly from pins.** Motors and relays need drivers, flyback diodes and a power supply sized for their current, separate from the logic supply where possible.

**Designing for the demo, not the deployment.** Lab Wi-Fi is strong and power is stable; fields and rooftops are neither. Test with weak signal, power cuts and a disconnected broker before calling it done.

**Skipping calibration.** An uncalibrated sensor gives numbers, not measurements. Two known reference points turn raw counts into meaning.

## Summary

An embedded system is a dedicated computer inside a machine, built around a microcontroller that reads sensors through GPIO, ADC and serial buses, drives actuators with digital outputs and PWM, and meets timing deadlines through interrupts or an RTOS. IoT layers connectivity, cloud platforms and applications on top, with lightweight protocols like MQTT matching the reality of small, sleepy, battery-powered devices. The craft lies in the constraints: limited memory, limited power, hostile environments and failures that must be safe. Master the sense–decide–act loop, respect the electrical boundary between code and hardware, design for disconnection and attack, and you can build devices that quietly do their one job for years. If you publish your project's dashboard as a static site, [GitHub Pages](/posts/github-pages.html) is a simple way to share it.
