// Client-side DE / EN internationalization module.
const STORAGE_KEY = 'gp-lang';

const MESSAGES = {
  de: {
    'common.skip': 'Zum Hauptinhalt springen',
    'common.menu': 'Menü',
    'common.close': 'Schließen',
    'common.cancel': 'Abbrechen',
    'common.save': 'Speichern',
    'common.discard': 'Verwerfen',
    'common.add': 'Hinzufügen',
    'common.remove': 'Entfernen',
    'common.copy': 'Kopieren',
    'common.download': 'Herunterladen',
    'common.show': 'Anzeigen',
    'common.hide': 'Verbergen',
    'common.none': 'Keine',
    'common.loading': 'Lade…',
    'common.toggle_dark': 'Zum dunklen Design wechseln',
    'common.toggle_light': 'Zum hellen Design wechseln',
    'common.switch_lang': 'Sprache wechseln (EN)',
    'common.notifications': 'Benachrichtigungen',
    'nav.dashboard': 'Dashboard',
    'nav.config': 'Konfiguration',
    'footer.server': 'Server',
    'footer.mqtt': 'MQTT',
    'footer.backend_ok': 'Backend erreichbar',
    'footer.backend_err': 'Backend nicht erreichbar',
    'footer.mqtt_disabled': 'MQTT deaktiviert',
    'footer.mqtt_on': 'MQTT verbunden',
    'footer.mqtt_off': 'MQTT getrennt',

    // Dashboard
    'dash.page_title': 'Dashboard | GridPythia',
    'dash.title': 'GridPythia Dashboard',
    'dash.opt_chip_none': 'Optimierung: —',
    'dash.opt_chip': 'Opt: {status} · {savings} EUR',
    'dash.next_opt': 'Nächste Opt:',
    'dash.kpi_net_cost': 'Nettokosten',
    'dash.kpi_naive': 'Basis: {val} EUR',
    'dash.kpi_savings': 'Ersparnis',
    'dash.kpi_savings_sub': 'ggü. Basisbetrieb',
    'dash.kpi_cost_rev': 'Kosten / Erlös',
    'dash.kpi_rev_sub': 'Einspeiseerlös: {val} EUR',
    'dash.kpi_optimizer': 'Optimierer',
    'dash.kpi_parity_ok': 'Simulation OK',
    'dash.kpi_parity_warn': 'Abweichung',
    'dash.kpi_no_data': 'Noch keine Optimierung',
    'dash.last_opt': 'Letzte Optimierung: {time} · {objective} · Ersparnis {savings} EUR',
    'dash.no_opt': 'Noch keine Optimierung ausgeführt',
    'dash.refresh': 'Prognosen aktualisieren',
    'dash.optimize': 'Jetzt optimieren',
    'dash.vacation': 'Urlaubsmodus',
    'dash.vacation_on': 'Urlaubsmodus aktiviert',
    'dash.vacation_off': 'Urlaubsmodus deaktiviert',
    'dash.appliances': 'Geräteprognosen',
    'dash.appliances_empty': 'Keine aktiven Geräteprognosen vorhanden.',
    'dash.appliances_slots': '{count} Slots',
    'dash.no_chart': 'Noch keine Daten verfügbar',
    'dash.pred_updated': 'Prognosen aktualisiert',
    'dash.opt_updated': 'Optimierung aktualisiert',
    'dash.config_reloaded': 'Konfiguration neu geladen',
    'dash.config_reloaded_restart': 'Konfiguration gespeichert – Server-Neustart für einige Änderungen erforderlich',
    'dash.fetching': 'Lade Prognosen…',
    'dash.optimizing': 'Optimierung läuft…',
    'dash.init_failed': 'Initialisierung fehlgeschlagen: {msg}',
    'dash.inv_no_data': 'Keine Daten',
    'dash.inv_fresh': 'Aktuell',
    'dash.inv_stale': 'Veraltet',
    'dash.inv_expired': 'Abgelaufen',
    'dash.inv_settings': 'Wechselrichter konfigurieren',
    'dash.inv_cap': 'Kapazität: {wh} Wh',
    'dash.inv_temp': 'Temp.: {t} °C',
    'dash.inv_max_out': 'Ausgang: {w} W',
    'dash.inv_max_ch': 'Laden: {w} W',
    'dash.age_s': 'vor {n} s',
    'dash.age_m': 'vor {n} min',
    'dash.age_h': 'vor {n} h',
    'tab.elecprice': 'Strompreis',
    'tab.feedin': 'Einspeisevergütung',
    'tab.load': 'Verbrauch',
    'tab.pv': 'PV-Prognose',
    'tab.weather': 'Wetter',
    'mode.0': 'Idle',
    'mode.1': 'Entladen',
    'mode.2': 'Entladen ZFI',
    'mode.3': 'AC-Laden',
    'mode.4': 'AC-Laden ZFI',

    // Config
    'cfg.page_title': 'Konfiguration | GridPythia',
    'cfg.title': 'GridPythia Konfiguration',
    'cfg.subtitle': 'Vollständige Verwaltung von config.yaml mit Validierung, Vorschau und Hot-Reload.',
    'cfg.nav_prediction': 'Prognosen',
    'cfg.nav_optimization': 'Optimierung',
    'cfg.nav_batteries': 'Batterien',
    'cfg.nav_inverters': 'Wechselrichter',
    'cfg.nav_server': 'Server & MQTT',
    'cfg.dirty': 'Ungespeicherte Änderungen',
    'cfg.clean': 'Alle Änderungen gespeichert',
    'cfg.yaml_preview': 'YAML-Vorschau / Export',
    'cfg.save': 'Konfiguration speichern',
    'cfg.saved': 'Konfiguration gespeichert und neu geladen',
    'cfg.copied': 'YAML in die Zwischenablage kopiert',
    'cfg.copy_failed': 'Kopieren fehlgeschlagen',
    'cfg.restart_badge': 'Neustart nötig',
    'cfg.restart_banner': 'Gespeichert. Für folgende Änderungen ist ein Server-Neustart erforderlich: {fields}',
    'cfg.error_summary': 'Bitte prüfe die markierten Eingaben:',
    'cfg.secret_saved': 'Gespeichert',
    'cfg.secret_clear': 'Gespeicherten Wert löschen',
    'cfg.secret_hint': 'Leer lassen, um den gespeicherten Wert beizubehalten.',
    'cfg.discard_title': 'Änderungen verwerfen?',
    'cfg.discard_body': 'Alle ungespeicherten Änderungen werden auf den zuletzt geladenen Stand zurückgesetzt.',
    'cfg.yaml_title': 'YAML-Vorschau (config.yaml)',
    'cfg.yaml_note': 'Geheimnisse (MQTT-Passwort, API-Key) sind in der Vorschau maskiert.',

    // Config sections & fields
    'cfg.sec_prediction': 'Prognosen (prediction)',
    'cfg.sub_location': 'Standort & Horizont',
    'cfg.latitude': 'Breitengrad (latitude)',
    'cfg.longitude': 'Längengrad (longitude)',
    'cfg.horizon': 'Horizont [h]',
    'cfg.dt_hours': 'Zeitschritt [h]',
    'cfg.dt_hint': '0.25 = 15 min, 0.5 = 30 min, 1.0 = 60 min',

    'cfg.sub_elecprice': 'Strompreis (electricprice)',
    'cfg.provider': 'Provider',
    'cfg.charges_kwh_spot': 'Netznutzungsentgelt / Aufschlag [EUR/kWh]',
    'cfg.charges_kwh_fixed': 'Nettopreis vor MwSt. [EUR/kWh]',
    'cfg.charges_hint_spot': 'Wird bei Spot-Tarifen zum Börsenpreis addiert.',
    'cfg.charges_hint_fixed': 'Bei Fixed ist dies der reine Netto-Arbeitspreis vor MwSt.',
    'cfg.vat_rate': 'MwSt.-Satz (vat_rate)',
    'cfg.vat_hint': 'Als Dezimalzahl, z. B. 0.19 für 19 %.',
    'cfg.cache_ttl': 'Cache-TTL [h]',
    'cfg.cache_ttl_hint': 'Leer lassen, um immer frisch abzurufen.',
    'cfg.bidding_zone': 'Gebotszone (bidding_zone)',
    'cfg.region': 'Region',
    'cfg.base_url': 'Base-URL',

    'cfg.sub_feedin': 'Einspeisevergütung (feedintariff)',
    'cfg.tariff_kwh': 'Vergütung [EUR/kWh]',

    'cfg.sub_load': 'Haushaltslast (load)',
    'cfg.load_path': 'CSV-Dateipfad',
    'cfg.country': 'Land (ISO-Code)',
    'cfg.subdivision': 'Bundesland / Region',
    'cfg.vacation_pct': 'Urlaubs-Perzentil (%)',
    'cfg.vacation_pct_hint': 'Wert zwischen 0 und 100 (exkl.). Standard: 5.',

    'cfg.sub_pv': 'PV-Prognose (pvforecast)',
    'cfg.pv_inverter_id': 'Wechselrichter-ID',
    'cfg.pv_peak_kw': 'Peak-Leistung [kWp]',
    'cfg.pv_tilt': 'Neigung [°]',
    'cfg.pv_azimuth': 'Ausrichtung / Azimut [°]',
    'cfg.pv_azimuth_help': 'Nord = 0°, Ost = 90°, Süd = 180°, West = 270°.',
    'cfg.pv_loss_pct': 'Systemverluste [%]',
    'cfg.pv_userhorizon': 'Benutzer-Horizont (°)',
    'cfg.pv_userhorizon_hint': 'Kommagetrennte Winkel, optional leer lassen.',
    'cfg.om_damping_morning': 'Dämpfung morgens',
    'cfg.om_damping_evening': 'Dämpfung abends',
    'cfg.om_partial_shading': 'Teilverschattung berücksichtigen',
    'cfg.om_weather_model': 'Wettermodell (optional)',
    'cfg.om_api_key': 'OpenMeteo API-Key (optional)',

    'cfg.sub_weather': 'Wetter (weather)',
    'cfg.weather_enabled': 'Wetter-Prognose und Tab aktivieren',

    'cfg.sec_optimization': 'Optimierung (optimization)',
    'cfg.sub_solver': 'Solver',
    'cfg.solver_provider': 'Solver-Provider',
    'cfg.solver_objective': 'Ziel (objective)',
    'cfg.obj_cost': 'Kosten minimieren (cost)',
    'cfg.obj_self': 'Eigenverbrauch maximieren (self_consumption)',
    'cfg.solver_time_limit': 'Zeitlimit [s]',
    'cfg.solver_mip_gap': 'Rel. Optimalitätslücke (mip_rel_gap)',
    'cfg.solver_extra_opts': 'Weitere Solver-Optionen (key/value)',
    'cfg.add_option': 'Option hinzufügen',
    'cfg.opt_key': 'Schlüssel',
    'cfg.opt_val': 'Wert',

    'cfg.sec_batteries': 'Batterien',
    'cfg.add_battery': 'Batterie hinzufügen',
    'cfg.remove_battery': 'Batterie entfernen',
    'cfg.battery_label': 'Batterie: {id}',
    'cfg.device_id': 'Geräte-ID (device_id)',
    'cfg.capacity_wh': 'Kapazität [Wh]',
    'cfg.charging_eff': 'Ladewirkungsgrad (0–1]',
    'cfg.discharging_eff': 'Entladewirkungsgrad (0–1]',
    'cfg.max_charge_w': 'Max. Ladeleistung [W]',
    'cfg.max_discharge_w': 'Max. Entladeleistung [W]',
    'cfg.initial_soc': 'Start-SoC [%]',
    'cfg.min_soc': 'Min. SoC',
    'cfg.max_soc': 'Max. SoC',
    'cfg.soc_mode_fixed': 'Fester Wert (%)',
    'cfg.soc_mode_table': 'Temperatur-Tabelle (°C → %)',
    'cfg.soc_table_help': 'Zwischen Temperaturpunkten wird linear interpoliert. Außerhalb gilt der nächste Endpunkt.',
    'cfg.temp_c': 'Temperatur [°C]',
    'cfg.soc_pct': 'SoC [%]',
    'cfg.add_point': 'Punkt hinzufügen',
    'cfg.terminal_target': 'Ziel-SoC Horizontende [%] (optional)',
    'cfg.terminal_penalty': 'Strafe pro %-Punkt [EUR]',
    'cfg.terminal_hint': 'Nur aktiv im cost-Modus bei Fixed-Strompreis, wenn Strafe > 0.',

    'cfg.sec_inverters': 'Wechselrichter',
    'cfg.add_inverter': 'Wechselrichter hinzufügen',
    'cfg.remove_inverter': 'Wechselrichter entfernen',
    'cfg.inverter_label': 'Wechselrichter: {id}',
    'cfg.battery_id': 'Zugeordnete Batterie',
    'cfg.has_pv': 'PV-Anlage angeschlossen',
    'cfg.zero_feed_in': 'Zero-Feed-In aktiv',
    'cfg.min_ac_out': 'Min. AC-Ausgang [W]',
    'cfg.max_ac_out': 'Max. AC-Ausgang [W]',
    'cfg.max_ac_charge': 'Max. AC-Laden [W]',
    'cfg.dc_to_ac_eff': 'DC→AC Wirkungsgrad [0–1]',
    'cfg.ac_to_dc_eff': 'AC→DC Wirkungsgrad [0–1]',
    'cfg.mode_switch_cost': 'Moduswechsel-Kosten [EUR]',
    'cfg.active_consumption': 'Eigenverbrauch aktiv [W]',

    'cfg.sec_server': 'Server & Integrationen (server)',
    'cfg.sub_server_general': 'Allgemein',
    'cfg.timezone': 'Zeitzone (IANA)',
    'cfg.status_max_age': 'Max. Alter Inverter-Status [s]',
    'cfg.bind_host': 'Bind-Adresse (bind_host)',
    'cfg.bind_port': 'Port (bind_port)',
    'cfg.sub_scheduler': 'Scheduler',
    'cfg.opt_interval': 'Optimierungsintervall [min]',
    'cfg.opt_interval_hint': 'Muss ein Teiler von 60 sein.',
    'cfg.dispatch_buffer': 'Start-Sicherheitsbuffer [s]',
    'cfg.dispatch_buffer_max': 'Max. adaptiver Buffer [s]',
    'cfg.sub_mqtt': 'MQTT',
    'cfg.mqtt_enabled': 'MQTT-Gateway aktivieren',
    'cfg.mqtt_broker': 'Broker-URL',
    'cfg.mqtt_client_id': 'Client-ID',
    'cfg.mqtt_topic_prefix': 'Topic-Präfix',
    'cfg.mqtt_username': 'Benutzername',
    'cfg.mqtt_password': 'Passwort',
    'cfg.sub_update': 'Auto-Update',
    'cfg.update_mode': 'Update-Modus',
    'cfg.update_branch': 'Branch',
    'cfg.update_remote': 'Remote',
    'cfg.update_now': 'Jetzt prüfen & aktualisieren',
    'cfg.update_checking': 'Prüfe auf Updates…',
    'cfg.update_up_to_date': 'Bereits auf dem neuesten Stand.',
    'cfg.update_restarting': 'Update ({ref}) installiert – Server startet neu…',
    'cfg.update_reconnected': 'Server ist wieder erreichbar – lade Seite neu…',
    'cfg.update_disabled_hint': "Auto-Update steht auf 'off'. Bitte zuerst 'master' oder 'release' wählen und speichern.",
    'cfg.update_save_first': 'Bitte geänderte Update-Einstellungen zuerst speichern.',

    // Validation
    'val.required': 'Dieses Feld ist erforderlich.',
    'val.number': 'Bitte eine gültige Zahl im erlaubten Bereich eingeben.',
    'val.dup_bat': 'Doppelte Batterie-ID: {id}',
    'val.dup_inv': 'Doppelte Wechselrichter-ID: {id}',
    'val.soc_range': 'Min. SoC darf Max. SoC nicht überschreiten.',
    'val.soc_table_empty': 'Temperatur-Tabelle benötigt mindestens einen Eintrag.',
    'val.terminal_target_req': 'Ziel-SoC ist erforderlich, wenn eine Strafe > 0 gesetzt ist.',
    'val.buffer_order': 'Start-Buffer darf Max. Buffer nicht überschreiten.',
    'val.unknown_bat': 'Unbekannte Batterie-ID in Wechselrichter {id}.',
  },
  en: {
    'common.skip': 'Skip to main content',
    'common.menu': 'Menu',
    'common.close': 'Close',
    'common.cancel': 'Cancel',
    'common.save': 'Save',
    'common.discard': 'Discard',
    'common.add': 'Add',
    'common.remove': 'Remove',
    'common.copy': 'Copy',
    'common.download': 'Download',
    'common.show': 'Show',
    'common.hide': 'Hide',
    'common.none': 'None',
    'common.loading': 'Loading…',
    'common.toggle_dark': 'Switch to dark theme',
    'common.toggle_light': 'Switch to light theme',
    'common.switch_lang': 'Switch language (DE)',
    'common.notifications': 'Notifications',
    'nav.dashboard': 'Dashboard',
    'nav.config': 'Configuration',
    'footer.server': 'Server',
    'footer.mqtt': 'MQTT',
    'footer.backend_ok': 'Backend reachable',
    'footer.backend_err': 'Backend unreachable',
    'footer.mqtt_disabled': 'MQTT disabled',
    'footer.mqtt_on': 'MQTT connected',
    'footer.mqtt_off': 'MQTT disconnected',

    // Dashboard
    'dash.page_title': 'Dashboard | GridPythia',
    'dash.title': 'GridPythia Dashboard',
    'dash.opt_chip_none': 'Optimization: —',
    'dash.opt_chip': 'Opt: {status} · {savings} EUR',
    'dash.next_opt': 'Next opt:',
    'dash.kpi_net_cost': 'Net cost',
    'dash.kpi_naive': 'Baseline: {val} EUR',
    'dash.kpi_savings': 'Savings',
    'dash.kpi_savings_sub': 'vs. naive baseline',
    'dash.kpi_cost_rev': 'Cost / Revenue',
    'dash.kpi_rev_sub': 'Feed-in revenue: {val} EUR',
    'dash.kpi_optimizer': 'Optimizer',
    'dash.kpi_parity_ok': 'Parity OK',
    'dash.kpi_parity_warn': 'Mismatch',
    'dash.kpi_no_data': 'No optimization yet',
    'dash.last_opt': 'Last optimization: {time} · {objective} · savings {savings} EUR',
    'dash.no_opt': 'No optimization run yet',
    'dash.refresh': 'Refresh predictions',
    'dash.optimize': 'Optimize now',
    'dash.vacation': 'Vacation mode',
    'dash.vacation_on': 'Vacation mode enabled',
    'dash.vacation_off': 'Vacation mode disabled',
    'dash.appliances': 'Appliance forecasts',
    'dash.appliances_empty': 'No active appliance load forecasts.',
    'dash.appliances_slots': '{count} slots',
    'dash.no_chart': 'No data available yet',
    'dash.pred_updated': 'Predictions updated',
    'dash.opt_updated': 'Optimization updated',
    'dash.config_reloaded': 'Configuration reloaded',
    'dash.config_reloaded_restart': 'Configuration saved – server restart required for some changes',
    'dash.fetching': 'Fetching predictions…',
    'dash.optimizing': 'Optimizing…',
    'dash.init_failed': 'Initialization failed: {msg}',
    'dash.inv_no_data': 'No data',
    'dash.inv_fresh': 'Fresh',
    'dash.inv_stale': 'Stale',
    'dash.inv_expired': 'Expired',
    'dash.inv_settings': 'Configure inverter',
    'dash.inv_cap': 'Capacity: {wh} Wh',
    'dash.inv_temp': 'Temp: {t} °C',
    'dash.inv_max_out': 'Output: {w} W',
    'dash.inv_max_ch': 'Charge: {w} W',
    'dash.age_s': '{n}s ago',
    'dash.age_m': '{n}m ago',
    'dash.age_h': '{n}h ago',
    'tab.elecprice': 'Electric Price',
    'tab.feedin': 'Feed-in Tariff',
    'tab.load': 'Load',
    'tab.pv': 'PV Forecast',
    'tab.weather': 'Weather',
    'mode.0': 'Idle',
    'mode.1': 'Discharge',
    'mode.2': 'Discharge ZFI',
    'mode.3': 'AC Charge',
    'mode.4': 'AC Charge ZFI',

    // Config
    'cfg.page_title': 'Configuration | GridPythia',
    'cfg.title': 'GridPythia Configuration',
    'cfg.subtitle': 'Full config.yaml management with validation, preview, and hot reload.',
    'cfg.nav_prediction': 'Predictions',
    'cfg.nav_optimization': 'Optimization',
    'cfg.nav_batteries': 'Batteries',
    'cfg.nav_inverters': 'Inverters',
    'cfg.nav_server': 'Server & MQTT',
    'cfg.dirty': 'Unsaved changes',
    'cfg.clean': 'All changes saved',
    'cfg.yaml_preview': 'YAML Preview / Export',
    'cfg.save': 'Save configuration',
    'cfg.saved': 'Configuration saved and reloaded',
    'cfg.copied': 'YAML copied to clipboard',
    'cfg.copy_failed': 'Copy failed',
    'cfg.restart_badge': 'Restart required',
    'cfg.restart_banner': 'Saved. Server restart required for: {fields}',
    'cfg.error_summary': 'Please review the highlighted fields:',
    'cfg.secret_saved': 'Saved',
    'cfg.secret_clear': 'Clear saved value',
    'cfg.secret_hint': 'Leave blank to keep the currently saved value.',
    'cfg.discard_title': 'Discard changes?',
    'cfg.discard_body': 'All unsaved edits will revert to the last loaded configuration.',
    'cfg.yaml_title': 'YAML Preview (config.yaml)',
    'cfg.yaml_note': 'Secrets (MQTT password, API key) are masked in this preview.',

    // Config sections & fields
    'cfg.sec_prediction': 'Predictions (prediction)',
    'cfg.sub_location': 'Location & Horizon',
    'cfg.latitude': 'Latitude',
    'cfg.longitude': 'Longitude',
    'cfg.horizon': 'Horizon [h]',
    'cfg.dt_hours': 'Time step [h]',
    'cfg.dt_hint': '0.25 = 15 min, 0.5 = 30 min, 1.0 = 60 min',

    'cfg.sub_elecprice': 'Electricity price (electricprice)',
    'cfg.provider': 'Provider',
    'cfg.charges_kwh_spot': 'Additional charges [EUR/kWh]',
    'cfg.charges_kwh_fixed': 'Net price before VAT [EUR/kWh]',
    'cfg.charges_hint_spot': 'Added on top of dynamic spot prices.',
    'cfg.charges_hint_fixed': 'For Fixed, this is the net tariff per kWh before VAT.',
    'cfg.vat_rate': 'VAT rate (vat_rate)',
    'cfg.vat_hint': 'Decimal ratio, e.g. 0.19 for 19%.',
    'cfg.cache_ttl': 'Cache TTL [h]',
    'cfg.cache_ttl_hint': 'Leave blank to always fetch fresh data.',
    'cfg.bidding_zone': 'Bidding zone',
    'cfg.region': 'Region',
    'cfg.base_url': 'Base URL',

    'cfg.sub_feedin': 'Feed-in tariff (feedintariff)',
    'cfg.tariff_kwh': 'Tariff [EUR/kWh]',

    'cfg.sub_load': 'Household load (load)',
    'cfg.load_path': 'CSV file path',
    'cfg.country': 'Country (ISO code)',
    'cfg.subdivision': 'Subdivision / Region',
    'cfg.vacation_pct': 'Vacation percentile (%)',
    'cfg.vacation_pct_hint': 'Value strictly between 0 and 100. Default: 5.',

    'cfg.sub_pv': 'PV Forecast (pvforecast)',
    'cfg.pv_inverter_id': 'Inverter ID',
    'cfg.pv_peak_kw': 'Peak power [kWp]',
    'cfg.pv_tilt': 'Tilt [°]',
    'cfg.pv_azimuth': 'Azimuth [°]',
    'cfg.pv_azimuth_help': 'North = 0°, East = 90°, South = 180°, West = 270°.',
    'cfg.pv_loss_pct': 'System losses [%]',
    'cfg.pv_userhorizon': 'User horizon (°)',
    'cfg.pv_userhorizon_hint': 'Comma-separated elevation angles; optional.',
    'cfg.om_damping_morning': 'Morning damping',
    'cfg.om_damping_evening': 'Evening damping',
    'cfg.om_partial_shading': 'Account for partial shading',
    'cfg.om_weather_model': 'Weather model (optional)',
    'cfg.om_api_key': 'OpenMeteo API key (optional)',

    'cfg.sub_weather': 'Weather (weather)',
    'cfg.weather_enabled': 'Enable weather forecast & dashboard tab',

    'cfg.sec_optimization': 'Optimization (optimization)',
    'cfg.sub_solver': 'Solver',
    'cfg.solver_provider': 'Solver provider',
    'cfg.solver_objective': 'Objective',
    'cfg.obj_cost': 'Minimize cost (cost)',
    'cfg.obj_self': 'Maximize self-consumption (self_consumption)',
    'cfg.solver_time_limit': 'Time limit [s]',
    'cfg.solver_mip_gap': 'Relative optimality gap (mip_rel_gap)',
    'cfg.solver_extra_opts': 'Extra solver options (key/value)',
    'cfg.add_option': 'Add option',
    'cfg.opt_key': 'Key',
    'cfg.opt_val': 'Value',

    'cfg.sec_batteries': 'Batteries',
    'cfg.add_battery': 'Add battery',
    'cfg.remove_battery': 'Remove battery',
    'cfg.battery_label': 'Battery: {id}',
    'cfg.device_id': 'Device ID (device_id)',
    'cfg.capacity_wh': 'Capacity [Wh]',
    'cfg.charging_eff': 'Charging efficiency (0–1]',
    'cfg.discharging_eff': 'Discharging efficiency (0–1]',
    'cfg.max_charge_w': 'Max charge power [W]',
    'cfg.max_discharge_w': 'Max discharge power [W]',
    'cfg.initial_soc': 'Initial SoC [%]',
    'cfg.min_soc': 'Min SoC',
    'cfg.max_soc': 'Max SoC',
    'cfg.soc_mode_fixed': 'Fixed value (%)',
    'cfg.soc_mode_table': 'Temperature table (°C → %)',
    'cfg.soc_table_help': 'Linearly interpolated between breakpoints; clamped to endpoints outside range.',
    'cfg.temp_c': 'Temperature [°C]',
    'cfg.soc_pct': 'SoC [%]',
    'cfg.add_point': 'Add point',
    'cfg.terminal_target': 'Terminal SoC target [%] (optional)',
    'cfg.terminal_penalty': 'Penalty per %-point [EUR]',
    'cfg.terminal_hint': 'Active in cost mode with Fixed price when penalty > 0.',

    'cfg.sec_inverters': 'Inverters',
    'cfg.add_inverter': 'Add inverter',
    'cfg.remove_inverter': 'Remove inverter',
    'cfg.inverter_label': 'Inverter: {id}',
    'cfg.battery_id': 'Associated battery',
    'cfg.has_pv': 'PV plane attached',
    'cfg.zero_feed_in': 'Zero-feed-in enabled',
    'cfg.min_ac_out': 'Min AC output [W]',
    'cfg.max_ac_out': 'Max AC output [W]',
    'cfg.max_ac_charge': 'Max AC charge [W]',
    'cfg.dc_to_ac_eff': 'DC→AC efficiency [0–1]',
    'cfg.ac_to_dc_eff': 'AC→DC efficiency [0–1]',
    'cfg.mode_switch_cost': 'Mode switch cost [EUR]',
    'cfg.active_consumption': 'Active consumption [W]',

    'cfg.sec_server': 'Server & Integrations (server)',
    'cfg.sub_server_general': 'General',
    'cfg.timezone': 'Timezone (IANA)',
    'cfg.status_max_age': 'Max inverter status age [s]',
    'cfg.bind_host': 'Bind host',
    'cfg.bind_port': 'Bind port',
    'cfg.sub_scheduler': 'Scheduler',
    'cfg.opt_interval': 'Optimization interval [min]',
    'cfg.opt_interval_hint': 'Must be a divisor of 60.',
    'cfg.dispatch_buffer': 'Initial dispatch buffer [s]',
    'cfg.dispatch_buffer_max': 'Max adaptive buffer [s]',
    'cfg.sub_mqtt': 'MQTT',
    'cfg.mqtt_enabled': 'Enable MQTT gateway',
    'cfg.mqtt_broker': 'Broker URL',
    'cfg.mqtt_client_id': 'Client ID',
    'cfg.mqtt_topic_prefix': 'Topic prefix',
    'cfg.mqtt_username': 'Username',
    'cfg.mqtt_password': 'Password',
    'cfg.sub_update': 'Auto-Update',
    'cfg.update_mode': 'Update mode',
    'cfg.update_branch': 'Branch',
    'cfg.update_remote': 'Remote',
    'cfg.update_now': 'Check & update now',
    'cfg.update_checking': 'Checking for updates…',
    'cfg.update_up_to_date': 'Already up to date.',
    'cfg.update_restarting': 'Update ({ref}) installed – restarting server…',
    'cfg.update_reconnected': 'Server is back online – reloading…',
    'cfg.update_disabled_hint': "Auto-update is 'off'. Choose 'master' or 'release' and save first.",
    'cfg.update_save_first': 'Please save modified update settings first.',

    // Validation
    'val.required': 'This field is required.',
    'val.number': 'Please enter a valid number within the allowed range.',
    'val.dup_bat': 'Duplicate battery ID: {id}',
    'val.dup_inv': 'Duplicate inverter ID: {id}',
    'val.soc_range': 'Min SoC cannot exceed Max SoC.',
    'val.soc_table_empty': 'Temperature table requires at least one row.',
    'val.terminal_target_req': 'Terminal SoC target is required when penalty > 0.',
    'val.buffer_order': 'Initial buffer cannot exceed max adaptive buffer.',
    'val.unknown_bat': 'Unknown battery ID referenced by inverter {id}.',
  },
};

function detectDefaultLang() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'de' || saved === 'en') return saved;
  } catch {
    // ignore storage errors
  }
  return (navigator.language || 'en').toLowerCase().startsWith('de') ? 'de' : 'en';
}

let currentLang = detectDefaultLang();
const listeners = new Set();

export function getLang() {
  return currentLang;
}

export function t(key, params) {
  const dict = MESSAGES[currentLang] || MESSAGES.en;
  let str = dict[key] ?? MESSAGES.en[key] ?? key;
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      str = str.replaceAll(`{${k}}`, String(v));
    }
  }
  return str;
}

export function applyTranslations(root = document) {
  document.documentElement.lang = currentLang;

  const titleKey = document.documentElement.dataset.titleKey;
  if (titleKey) {
    document.title = t(titleKey);
  }

  for (const el of root.querySelectorAll('[data-i18n]')) {
    el.textContent = t(el.dataset.i18n);
  }
  for (const el of root.querySelectorAll('[data-i18n-aria-label]')) {
    el.setAttribute('aria-label', t(el.dataset.i18nAriaLabel));
  }
  for (const el of root.querySelectorAll('[data-i18n-title]')) {
    el.setAttribute('title', t(el.dataset.i18nTitle));
  }
  for (const el of root.querySelectorAll('[data-i18n-placeholder]')) {
    el.setAttribute('placeholder', t(el.dataset.i18nPlaceholder));
  }
}

export function setLang(lang) {
  const next = lang === 'de' ? 'de' : 'en';
  if (next === currentLang) return;
  currentLang = next;
  try {
    localStorage.setItem(STORAGE_KEY, currentLang);
  } catch {
    // ignore storage errors
  }
  applyTranslations(document);
  for (const cb of listeners) {
    try {
      cb(currentLang);
    } catch {
      // keep notifying
    }
  }
}

export function onLangChange(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function initLangToggle(buttonEl) {
  applyTranslations(document);
  if (buttonEl) {
    const updateBtn = () => {
      buttonEl.textContent = currentLang.toUpperCase();
      buttonEl.setAttribute('aria-label', t('common.switch_lang'));
    };
    updateBtn();
    onLangChange(updateBtn);
    buttonEl.addEventListener('click', () => {
      setLang(currentLang === 'de' ? 'en' : 'de');
    });
  }
}
