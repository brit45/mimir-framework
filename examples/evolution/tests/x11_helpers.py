#!/usr/bin/env python3
"""Bounded X11 test: inject events only into the spawned game's own window.

No external Python packages, pointer warping, clipboard writes or shell commands.
Run from the repository root with DISPLAY available.
"""
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[3]
binary = root / 'build-evolution/bin/mimir_evolution'
lib = C.CDLL('libX11.so.6')
Display = C.c_void_p
Window = C.c_ulong
lib.XOpenDisplay.argtypes = [C.c_char_p]
lib.XOpenDisplay.restype = Display
lib.XDefaultRootWindow.argtypes = [Display]
lib.XDefaultRootWindow.restype = Window
lib.XQueryTree.argtypes = [Display, Window, C.POINTER(Window), C.POINTER(Window), C.POINTER(C.POINTER(Window)), C.POINTER(C.c_uint)]
lib.XFetchName.argtypes = [Display, Window, C.POINTER(C.c_char_p)]
lib.XFree.argtypes = [C.c_void_p]
lib.XInternAtom.argtypes = [Display, C.c_char_p, C.c_int]
lib.XInternAtom.restype = C.c_ulong
lib.XGetWindowProperty.argtypes = [Display, Window, C.c_ulong, C.c_long, C.c_long, C.c_int, C.c_ulong, C.POINTER(C.c_ulong), C.POINTER(C.c_int), C.POINTER(C.c_ulong), C.POINTER(C.c_ulong), C.POINTER(C.POINTER(C.c_ubyte))]
lib.XKeysymToKeycode.argtypes = [Display, C.c_ulong]
lib.XKeysymToKeycode.restype = C.c_uint
lib.XKeycodeToKeysym.argtypes = [Display, C.c_uint, C.c_int]
lib.XKeycodeToKeysym.restype = C.c_ulong
lib.XStringToKeysym.argtypes = [C.c_char_p]
lib.XStringToKeysym.restype = C.c_ulong
lib.XSendEvent.argtypes = [Display, Window, C.c_int, C.c_long, C.c_void_p]
lib.XFlush.argtypes = [Display]
lib.XCloseDisplay.argtypes = [Display]

class InputEvent(C.Structure):
    _fields_ = [('type', C.c_int), ('serial', C.c_ulong), ('send_event', C.c_int), ('display', Display), ('window', Window), ('root', Window), ('subwindow', Window), ('time', C.c_ulong), ('x', C.c_int), ('y', C.c_int), ('x_root', C.c_int), ('y_root', C.c_int), ('state', C.c_uint), ('detail', C.c_uint), ('same_screen', C.c_int)]

class Event(C.Union):
    _fields_ = [('input', InputEvent), ('pad', C.c_long * 24)]

display = lib.XOpenDisplay(None)
if not display:
    raise SystemExit('X11 display unavailable')
root_window = lib.XDefaultRootWindow(display)
pid_atom = lib.XInternAtom(display, b'_NET_WM_PID', 0)

def owner(window):
    actual, fmt, count, remaining = C.c_ulong(), C.c_int(), C.c_ulong(), C.c_ulong()
    data = C.POINTER(C.c_ubyte)()
    lib.XGetWindowProperty(display, window, pid_atom, 0, 1, 0, 0, C.byref(actual), C.byref(fmt), C.byref(count), C.byref(remaining), C.byref(data))
    value = C.cast(data, C.POINTER(C.c_ulong))[0] if data and count.value else 0
    if data:
        lib.XFree(data)
    return value

def find(window, pid):
    name = C.c_char_p()
    if lib.XFetchName(display, window, C.byref(name)) and name:
        title = name.value.decode(errors='replace')
        lib.XFree(name)
        if 'Atelier du vivant' in title and owner(window) == pid:
            return window
    parent, tree_root, count = Window(), Window(), C.c_uint()
    children = C.POINTER(Window)()
    if lib.XQueryTree(display, window, C.byref(tree_root), C.byref(parent), C.byref(children), C.byref(count)):
        handles = list(children[:count.value])
        if children:
            lib.XFree(children)
        for child in handles:
            match = find(child, pid)
            if match:
                return match
    return None

def send(window, kind, detail, state=0, x=0, y=0):
    event = Event()
    event.input = InputEvent(kind, 0, 1, display, window, root_window, 0, int(time.monotonic() * 1000) & 0xffffffff, x, y, x, y, state, detail, 1)
    mask = {2: 1, 3: 2, 4: 4, 5: 8}[kind]
    if not lib.XSendEvent(display, window, 0, mask, C.byref(event)):
        raise RuntimeError('XSendEvent failed')
    lib.XFlush(display)

def key(window, symbol, control=False, shift=False):
    keysym = ord(symbol) if len(symbol) == 1 else lib.XStringToKeysym(symbol.encode())
    code = lib.XKeysymToKeycode(display, keysym)
    if not code:
        raise RuntimeError('Unmapped key: ' + symbol)
    level_shift = lib.XKeycodeToKeysym(display, code, 0) != keysym and lib.XKeycodeToKeysym(display, code, 1) == keysym
    state = (4 if control else 0) | (1 if shift or level_shift else 0)
    send(window, 2, code, state)
    send(window, 3, code, state)
    time.sleep(.045)

def assert_applied(window, process, kind, length):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and process.poll() is None:
        name = C.c_char_p()
        if lib.XFetchName(display, window, C.byref(name)) and name:
            title = name.value.decode(errors='replace')
            lib.XFree(name)
            if kind in title and f'{length} bases' in title:
                return
        time.sleep(.05)
    raise RuntimeError(f'Expected applied sequence: {kind}, {length} bases')

def type_text(window, text):
    for character in text:
        key(window, character)

def click(window, x, y):
    send(window, 4, 1, x=x, y=y)
    send(window, 5, 1, x=x, y=y)
    time.sleep(.3)

